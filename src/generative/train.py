"""Entraînement des imputeurs génératifs (VAE, GAIN, diffusion) et écriture de leurs reconstructions
au format standard. Appelé par notebooks/projet_complet.ipynb (partie 4).
"""
from __future__ import annotations

import json
import time

import torch

from .. import config as C
from ..recon_io import save_blood_recon, save_quijote_recon
from ..utils import ensure_dir, save_json
from .common import blood_tensors, quijote_tensors, quijote_to_physical
from .diffusion import DiffusionImputer
from .gain import GAINImputer
from .vae import VAEImputer

MODELS = {"vae": VAEImputer, "gain": GAINImputer, "diffusion": DiffusionImputer}

# hp : hyperparamètres du modèle ; fit : boucle ; infer : arguments d'imputation finale
# Budgets calibrés sur RTX 4050 portable (~3 h au total, dont ~2 h pour la diffusion sur images).
PRESETS = {
    "full": {
        ("vae", "quijote"): dict(hp=dict(zdim=16, beta=1.0, sigma=0.1, lr=1e-3),
                                 fit=dict(epochs=600, batch_size=64, eval_every=10)),
        ("gain", "quijote"): dict(hp=dict(alpha=100.0), fit=dict(epochs=1000, batch_size=64, eval_every=20)),
        ("diffusion", "quijote"): dict(hp=dict(lr=1e-3), fit=dict(epochs=600, batch_size=64, eval_every=25,
                                                           probe_kw=dict(steps=25, n_samples=1)),
                                       infer=dict(steps=50, n_samples=10)),
        ("vae", "blood"): dict(hp=dict(zdim=128, beta=1.0, sigma=0.1, lr=1e-3),
                               fit=dict(epochs=40, batch_size=128, eval_every=2, aug=True)),
        ("gain", "blood"): dict(hp=dict(alpha=100.0), fit=dict(epochs=25, batch_size=64, eval_every=1, aug=True)),
        ("diffusion", "blood"): dict(hp=dict(), fit=dict(epochs=40, batch_size=64, eval_every=4, aug=True,
                                                         probe_n=256, probe_kw=dict(steps=20, n_samples=1)),
                                     infer=dict(steps=50, n_samples=2)),
    },
}
# préréglage « quick » : mêmes modèles, quelques epochs (vérifier que tout tourne)
PRESETS["quick"] = {k: dict(hp=dict(v["hp"], **({"ch": 32} if k == ("diffusion", "quijote") else
                                               {"ch": (16, 32, 64)} if k == ("diffusion", "blood") else {})),
                            fit=dict(v["fit"], epochs=2, eval_every=1, probe_n=64),
                            infer=dict(v.get("infer", {}), steps=5, n_samples=2) if "infer" in v else {})
                    for k, v in PRESETS["full"].items()}


def run(model: str, ds: str, preset: str = "full", seed: int = C.SEED, epochs: int | None = None):
    """Entraîne `model` sur `ds` (données corrompues), écrit la reconstruction standard,
    les poids (results/models/) et l'historique (results/tables/gen_history_*.json)."""
    cfg = PRESETS[preset][(model, ds)]
    fit, infer = dict(cfg["fit"]), cfg.get("infer", {})
    if epochs:
        fit["epochs"] = epochs
    t0 = time.time()
    print(f"\n=== {model} / {ds} ({preset}) ===", flush=True)

    if ds == "quijote":
        q = quijote_tensors()
        z, obs, sp = q["z"], q["obs"], q["split"]
        imp = MODELS[model]("quijote", seed=seed, **cfg["hp"], **({"k": q["k"]} if model == "diffusion" else {}))
        tr, va = torch.as_tensor(sp["train"]), torch.as_tensor(sp["val"])
        imp.fit(z[tr], obs[tr], z[va], obs[va], **fit)
        pred = imp.impute_batched(z, obs, bs=500, **infer)              # 2000 spectres, contexte = tout l'observé
        Pk = quijote_to_physical(pred, q["scaler"])
        path = save_quijote_recon(model, Pk, notes=json.dumps(dict(cfg, best_epoch=imp.best_epoch), default=str))
    else:
        rng = "-1_1" if model == "diffusion" else "0_1"
        bt = blood_tensors(rng)
        imp = MODELS[model]("blood", seed=seed, **cfg["hp"])
        imp.fit(*bt["train"], *bt["val"], **fit)
        out = {}
        for s in C.SPLITS:
            x, o = bt[s]
            p = imp.impute_batched(x, o, bs=256, **infer)
            out[s] = ((p + 1) / 2 if rng == "-1_1" else p).clamp(0, 1).permute(0, 2, 3, 1).numpy()
            print(f"  imputation {s}: {len(x)} images ({time.time() - t0:.0f}s)", flush=True)
        path = save_blood_recon(model, out, notes=json.dumps(dict(cfg, best_epoch=imp.best_epoch), default=str))

    ensure_dir(C.MODELS_DIR)
    torch.save({"state": imp.state(), "hp": cfg["hp"]}, C.MODELS_DIR / f"gen_{ds}_{model}.pt")
    save_json(dict(model=model, dataset=ds, preset=preset, seed=seed, best_epoch=imp.best_epoch,
                   best_probe_mae=imp.best_probe_mae, minutes=round((time.time() - t0) / 60, 1),
                   history=imp.history), C.TABLES_DIR / f"gen_history_{ds}_{model}.json")
    print(f"→ {path}  (best epoch {imp.best_epoch}, probe MAE {imp.best_probe_mae:.4f}, "
          f"{(time.time() - t0) / 60:.1f} min)", flush=True)


def load_imputer(model: str, ds: str):
    """Recharge un imputeur entraîné (poids + hyperparamètres sauvés par `run`), en mode évaluation."""
    ck = torch.load(C.MODELS_DIR / f"gen_{ds}_{model}.pt", map_location="cpu")
    extra = {"k": quijote_tensors()["k"]} if (model == "diffusion" and ds == "quijote") else {}
    imp = MODELS[model](ds, **ck["hp"], **extra)
    imp.load_state(ck["state"])
    imp.train_mode(False)
    return imp
