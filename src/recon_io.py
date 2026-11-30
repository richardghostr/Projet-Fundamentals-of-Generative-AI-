"""Format commun des reconstructions, pour que chaque méthode puisse être évaluée de la même façon.

Toute méthode (baseline, VAE, GAN, diffusion) produit un seul fichier, et le pipeline
d'évaluation (src/evaluate.py) le consomme sans rien savoir de la méthode.

Quijote  → results/recon/quijote/<method>.npz
    Pk : float64 (2000, 500), P(k) en unités physiques (Mpc/h)^3, pas en log,
         aucune valeur NaN, toutes > 0, indexé comme le fichier d'origine (les 2000 lignes).
Blood64  → results/recon/blood64/<method>.npz
    train_images, val_images, test_images : uint8 (N, 64, 64, 3), même format que l'original.
Métadonnées (les deux) : method (str), fit_on (str, ex. "train_corrupted"), notes (str).

Règle d'assemblage : les entrées observées doivent rester identiques aux données corrompues ;
seules les entrées masquées sont remplacées. `save_*` applique `assemble`, puis vérifie le résultat.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .utils import ensure_dir


def assemble(observed: np.ndarray, predicted: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """x_final = observé là où mask=False, prédiction là où mask=True.

    mask : True = manquant. Pour les images (N,H,W,3), un mask (N,H,W) est diffusé sur les canaux.
    """
    if mask.ndim == observed.ndim - 1:
        mask = mask[..., None]
    return np.where(mask, predicted, observed)


# --------------------------------------------------------------------------- Quijote
def save_quijote_recon(method: str, Pk_pred: np.ndarray, fit_on: str = "train_corrupted",
                       notes: str = "") -> str:
    from .data_quijote import load_quijote_corrupted
    corr = load_quijote_corrupted()
    Pk = assemble(np.nan_to_num(corr["Pk"], nan=1.0), Pk_pred.astype(np.float64), corr["mask"])
    check_quijote_recon(Pk, corr)
    path = ensure_dir(C.RECON_DIR / C.DS_QUIJOTE) / f"{method}.npz"
    np.savez_compressed(path, Pk=Pk, method=method, fit_on=fit_on, notes=notes)
    return str(path)


def check_quijote_recon(Pk: np.ndarray, corr: dict) -> None:
    assert Pk.shape == (C.QUIJOTE_N, C.QUIJOTE_BINS), f"forme {Pk.shape}"
    assert np.isfinite(Pk).all(), "NaN/inf dans la reconstruction"
    assert (Pk > 0).all(), "P(k) doit être > 0 (on passe au log10 ensuite)"
    obs = ~corr["mask"]
    assert np.allclose(Pk[obs], corr["Pk"][obs], rtol=1e-9), "valeurs observées modifiées !"


def load_quijote_recon(method: str) -> np.ndarray:
    from .data_quijote import load_quijote_corrupted
    Pk = np.load(C.RECON_DIR / C.DS_QUIJOTE / f"{method}.npz")["Pk"]
    check_quijote_recon(Pk, load_quijote_corrupted())
    return Pk


# --------------------------------------------------------------------------- BloodMNIST
def save_blood_recon(method: str, images_pred: dict[str, np.ndarray],
                     fit_on: str = "train_corrupted", notes: str = "") -> str:
    """images_pred[split] : uint8 (N,64,64,3) ou float dans [0,1]."""
    from .data_blood import load_blood_corrupted
    corr = load_blood_corrupted()
    out = {}
    for s in C.SPLITS:
        pred = images_pred[s]
        if pred.dtype != np.uint8:
            pred = np.round(np.clip(pred, 0, 1) * 255).astype(np.uint8)
        out[f"{s}_images"] = assemble(corr[s]["images"], pred, corr[s]["mask"])
    check_blood_recon(out, corr)
    path = ensure_dir(C.RECON_DIR / C.DS_BLOOD) / f"{method}.npz"
    np.savez_compressed(path, **out, method=method, fit_on=fit_on, notes=notes)
    return str(path)


def check_blood_recon(rec: dict, corr: dict) -> None:
    for s in C.SPLITS:
        x = rec[f"{s}_images"]
        assert x.dtype == np.uint8 and x.shape == corr[s]["images"].shape, f"{s}: {x.dtype} {x.shape}"
        obs = ~corr[s]["mask"]
        assert np.array_equal(x[obs], corr[s]["images"][obs]), f"{s}: pixels observés modifiés !"


def load_blood_recon(method: str) -> dict[str, np.ndarray]:
    from .data_blood import load_blood_corrupted
    d = np.load(C.RECON_DIR / C.DS_BLOOD / f"{method}.npz")
    rec = {f"{s}_images": d[f"{s}_images"] for s in C.SPLITS}
    check_blood_recon(rec, load_blood_corrupted())
    return {s: rec[f"{s}_images"] for s in C.SPLITS}


def list_methods(dataset: str) -> list[str]:
    d = C.RECON_DIR / dataset
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []
