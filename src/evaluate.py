"""Pipeline d'évaluation unique : configs A/B/C (référence) puis, pour chaque reconstruction
déposée dans results/recon/<dataset>/<method>.npz, l'évaluation a priori (données) et
a posteriori (D, E, fraction récupérée).

    A : train clean      / test clean
    B : train clean      / test corrupted
    C : train corrupted  / test corrupted
    D : train clean      / test reconstructed      (même modèle que A et B, mis en cache)
    E : train recon.     / test reconstructed

Usage :
    bench = QuijoteBench(); df = bench.run(["mean", "knn", "interp", "vae"])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .data_blood import load_blood_clean_for_eval, load_blood_corrupted
from .data_quijote import (DownstreamScaler, get_quijote_split, load_quijote_clean_for_eval,
                           load_quijote_corrupted)
from .downstream import (BloodCNN, QuijoteMLP, cached, predict_cnn, predict_mlp, train_cnn,
                         train_mlp)
from .recon_io import list_methods, load_blood_recon, load_quijote_recon
from .utils import ensure_dir


def _tag(dataset: str, method: str) -> str:
    """Nom de cache du modèle E, invalidé automatiquement si la reconstruction est régénérée."""
    mtime = int((C.RECON_DIR / dataset / f"{method}.npz").stat().st_mtime)
    return f"recon_{method}_{mtime}"


def _aggregate(rows: list[dict]) -> dict:
    """Moyenne sur les seeds (+ écart-type des colonnes numériques)."""
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number")
    out = {c: df[c].iloc[0] for c in df.columns if c not in num.columns}
    out.update(num.mean().to_dict())
    if len(df) > 1:
        out.update({f"{c}_std": v for c, v in num.std().to_dict().items() if c != "seed"})
    out.pop("seed", None)
    return out


# =========================================================================== Quijote
class QuijoteBench:
    MAIN = "R2_mean"

    def __init__(self, seeds=(C.SEED,), verbose: bool = False):
        self.seeds, self.verbose = list(seeds), verbose
        self.corr = load_quijote_corrupted()
        self.clean = load_quijote_clean_for_eval()
        self.split = get_quijote_split()
        tr = self.split["train"]
        # normalisation imposée du MLP aval : statistiques du train propre (sujet, §3)
        self.sc = DownstreamScaler.fit(self.clean["Pk"][tr], self.clean["params"][tr])
        self.Y = {s: self.sc.y(self.clean["params"][i]) for s, i in self.split.items()}
        self.ref = None

    def _X(self, Pk, s):
        return self.sc.x(Pk[self.split[s]])

    def _model(self, Pk_train_source, tag, seed):
        """Entraîne (ou recharge) le MLP sur train/val de la source donnée."""
        return cached(f"quijote_mlp_{tag}_s{seed}",
                      lambda: train_mlp(self._X(Pk_train_source, "train"), self.Y["train"],
                                        self._X(Pk_train_source, "val"), self.Y["val"],
                                        seed=seed, verbose=self.verbose),
                      QuijoteMLP)

    def _score(self, model, Pk_test_source):
        pred = self.sc.y_inv(predict_mlp(model, self._X(Pk_test_source, "test")))
        return M.r2_per_param(self.clean["params"][self.split["test"]], pred)

    def reference(self) -> pd.DataFrame:
        rows = {"A": [], "B": [], "C": []}
        for sd in self.seeds:
            m_clean = self._model(self.clean["Pk"], "clean", sd)
            m_corr = self._model(self.corr["Pk"], "corrupted", sd)
            rows["A"].append(dict(seed=sd, **self._score(m_clean, self.clean["Pk"])))
            rows["B"].append(dict(seed=sd, **self._score(m_clean, self.corr["Pk"])))
            rows["C"].append(dict(seed=sd, **self._score(m_corr, self.corr["Pk"])))
        self.ref = {c: _aggregate(r) for c, r in rows.items()}
        return pd.DataFrame([dict(config=c, method="-", **v) for c, v in self.ref.items()])

    def evaluate(self, method: str) -> tuple[list[dict], dict]:
        if self.ref is None:
            self.reference()
        Pk_rec = load_quijote_recon(method)
        data = M.quijote_missing_errors(Pk_rec, self.clean["Pk"], self.corr["mask"],
                                        self.split["test"])
        rD, rE = [], []
        for sd in self.seeds:
            rD.append(dict(seed=sd, **self._score(self._model(self.clean["Pk"], "clean", sd), Pk_rec)))
            rE.append(dict(seed=sd, **self._score(self._model(Pk_rec, _tag(C.DS_QUIJOTE, method), sd), Pk_rec)))
        out = []
        scal = {k: v for k, v in data.items() if np.isscalar(v)}
        for cfg, r in (("D", rD), ("E", rE)):
            row = dict(config=cfg, method=method, **_aggregate(r), **scal)
            for key in [f"R2_{n}" for n in C.PARAM_NAMES] + ["R2_mean"]:
                row[f"frac_{key}"] = M.recovered_fraction(row[key], self.ref["A"][key], self.ref["B"][key])
            out.append(row)
        return out, data

    def run(self, methods=None, save: bool = True) -> pd.DataFrame:
        methods = methods or list_methods(C.DS_QUIJOTE)
        df = [self.reference()]
        curves = {}
        for m in methods:
            rows, data = self.evaluate(m)
            df.append(pd.DataFrame(rows))
            curves[m] = data["mae_vs_k"]
            if self.verbose:
                print(f"[quijote] {m}: MAE(log10P, manquants)={data['MAE_log10P']:.4f}")
        df = pd.concat(df, ignore_index=True)
        if save:
            ensure_dir(C.TABLES_DIR)
            df.to_csv(C.TABLES_DIR / "quijote_results.csv", index=False)
            np.savez(C.TABLES_DIR / "quijote_mae_vs_k.npz", k=self.corr["k"], **curves)
        return df


# =========================================================================== BloodMNIST
class BloodBench:
    MAIN = "accuracy"

    def __init__(self, seeds=(C.SEED,), verbose: bool = False):
        self.seeds, self.verbose = list(seeds), verbose
        self.corr = load_blood_corrupted()
        self.clean = load_blood_clean_for_eval()
        self.y = {s: self.clean[s]["labels"] for s in C.SPLITS}
        self.ref = None

    def _model(self, imgs: dict, tag, seed):
        return cached(f"blood{C.BLOOD_RES}_cnn_{tag}_s{seed}",
                      lambda: train_cnn(imgs["train"], self.y["train"], imgs["val"], self.y["val"],
                                        seed=seed, verbose=self.verbose),
                      BloodCNN)

    def _score(self, model, imgs: dict):
        return M.classif_scores(self.y["test"], predict_cnn(model, imgs["test"]))

    def _imgs(self, src):
        return {s: src[s]["images"] for s in C.SPLITS}

    def reference(self) -> pd.DataFrame:
        clean, corr = self._imgs(self.clean), self._imgs(self.corr)
        rows = {"A": [], "B": [], "C": []}
        for sd in self.seeds:
            m_clean, m_corr = self._model(clean, "clean", sd), self._model(corr, "corrupted", sd)
            rows["A"].append(dict(seed=sd, **self._score(m_clean, clean)))
            rows["B"].append(dict(seed=sd, **self._score(m_clean, corr)))
            rows["C"].append(dict(seed=sd, **self._score(m_corr, corr)))
        self.ref = {c: _aggregate(r) for c, r in rows.items()}
        return pd.DataFrame([dict(config=c, method="-", **v) for c, v in self.ref.items()])

    def evaluate(self, method: str) -> list[dict]:
        if self.ref is None:
            self.reference()
        rec = load_blood_recon(method)
        data = M.blood_missing_errors(rec["test"], self.clean["test"]["images"],
                                      self.corr["test"]["mask"])
        rD, rE = [], []
        for sd in self.seeds:
            rD.append(dict(seed=sd, **self._score(self._model(self._imgs(self.clean), "clean", sd), rec)))
            rE.append(dict(seed=sd, **self._score(self._model(rec, _tag(C.DS_BLOOD, method), sd), rec)))
        out = []
        for cfg, r in (("D", rD), ("E", rE)):
            row = dict(config=cfg, method=method, **_aggregate(r), **data)
            for key in ("accuracy", "macro_F1"):
                row[f"frac_{key}"] = M.recovered_fraction(row[key], self.ref["A"][key], self.ref["B"][key])
            out.append(row)
        return out

    def run(self, methods=None, save: bool = True) -> pd.DataFrame:
        methods = methods or list_methods(C.DS_BLOOD)
        df = [self.reference()] + [pd.DataFrame(self.evaluate(m)) for m in methods]
        df = pd.concat(df, ignore_index=True)
        if save:
            ensure_dir(C.TABLES_DIR)
            df.to_csv(C.TABLES_DIR / f"{C.DS_BLOOD}_results.csv", index=False)
        return df
