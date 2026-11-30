"""Baselines de reconstruction. Celles qui ont besoin de statistiques les calculent sur le train corrompu,
puis appliquées aux trois splits. Aucune ne voit les données propres.

Quijote  : mean, knn, interp (le long de k, en log-log)
Blood64  : mean (moyenne par pixel/canal des pixels observés), inpaint_telea, inpaint_ns (OpenCV)
"""
from __future__ import annotations

import numpy as np
from sklearn.impute import KNNImputer

from .data_quijote import CorruptedScaler


# =========================================================================== Quijote
def quijote_mean(Pk_corr: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Moyenne par bin de log10 P(k) sur les valeurs observées du train corrompu."""
    mu = np.nanmean(np.log10(Pk_corr[train_idx]), axis=0)
    logP = np.log10(Pk_corr)
    return 10 ** np.where(np.isnan(logP), mu[None, :], logP)


def quijote_knn(Pk_corr: np.ndarray, train_idx: np.ndarray, n_neighbors: int = 10) -> np.ndarray:
    """KNN en espace log10 standardisé (distance nan-euclidienne sur les bins co-observés).

    Avec ~25 % de bins observés, deux spectres partagent ~31 bins en moyenne : suffisant
    pour calculer une distance, mais c'est bruité, d'où weights="distance".
    """
    sc = CorruptedScaler.fit(Pk_corr[train_idx])
    Z = sc.to_z(Pk_corr)
    imp = KNNImputer(n_neighbors=n_neighbors, weights="distance").fit(Z[train_idx])
    return sc.from_z(imp.transform(Z))


def quijote_interp(Pk_corr: np.ndarray, k: np.ndarray, extrapolate: str = "linear") -> np.ndarray:
    """Interpolation linéaire en (log k, log P) entre bins observés, spectre par spectre.

    N'utilise aucune statistique d'entraînement (méthode purement locale).
    Bords : extrapolation linéaire avec la pente des 2 bins observés extrêmes, ou constante.
    """
    lk = np.log10(k)
    out = np.empty_like(Pk_corr)
    for i, row in enumerate(np.log10(Pk_corr)):
        o = ~np.isnan(row)
        x, y = lk[o], row[o]
        r = np.interp(lk, x, y)
        if extrapolate == "linear" and len(x) >= 2:
            lo, hi = lk < x[0], lk > x[-1]
            r[lo] = y[0] + (lk[lo] - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
            r[hi] = y[-1] + (lk[hi] - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        out[i] = 10 ** r
    return out


def select_by_self_masking(Pk_corr: np.ndarray, val_idx: np.ndarray, impute_fn, frac: float = 0.15,
                           seed: int = 0) -> float:
    """Choix d'hyperparamètres sans données propres : on cache `frac` des bins observés du val,
    on les impute, on mesure la MAE sur log10 P. (Même idée que l'entraînement auto-supervisé
    des modèles génératifs.) `impute_fn(Pk_masked) -> Pk_rec`.
    """
    rng = np.random.default_rng(seed)
    P = Pk_corr.copy()
    obs = ~np.isnan(P)
    hide = np.zeros_like(obs)
    hide[val_idx] = obs[val_idx] & (rng.random(obs[val_idx].shape) < frac)
    P[hide] = np.nan
    rec = impute_fn(P)
    return float(np.abs(np.log10(rec[hide]) - np.log10(Pk_corr[hide])).mean())


# =========================================================================== BloodMNIST
def blood_mean(corr: dict) -> dict[str, np.ndarray]:
    """Moyenne par position (h, w) et par canal des pixels observés du train corrompu.

    Le centre de l'image est presque toujours dans le bloc masqué, donc on y a peu d'observations :
    repli sur la moyenne globale par canal quand une position a < 30 observations.
    """
    X = corr["train"]["images"].astype(np.float64)
    obs = (~corr["train"]["mask"])[..., None].astype(np.float64)
    cnt = obs.sum(0)                                     # (H,W,1)
    mean_pos = (X * obs).sum(0) / np.maximum(cnt, 1)     # (H,W,3)
    mean_ch = (X * obs).sum((0, 1, 2)) / obs.sum()       # (3,)
    fill = np.where(cnt >= 30, mean_pos, mean_ch[None, None, :])
    fill = np.round(fill).astype(np.uint8)
    return {s: np.where(corr[s]["mask"][..., None], fill[None], corr[s]["images"])
            for s in corr}


def blood_inpaint(corr: dict, method: str = "telea", radius: int = 3) -> dict[str, np.ndarray]:
    """Inpainting classique OpenCV (Telea 2004 ou Navier-Stokes), image par image."""
    import cv2  # pip install opencv-python-headless

    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    out = {}
    for s, d in corr.items():
        imgs, masks = d["images"], d["mask"].astype(np.uint8) * 255
        out[s] = np.stack([cv2.inpaint(np.ascontiguousarray(im), m, radius, flag)
                           for im, m in zip(imgs, masks)])
    return out
