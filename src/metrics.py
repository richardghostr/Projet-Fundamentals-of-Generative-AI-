"""Métriques : niveau tâche (R², accuracy, macro-F1, fraction récupérée) et niveau données
(erreur calculée sur les seules entrées manquantes)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, r2_score

from . import config as C


# --------------------------------------------------------------------------- niveau tâche
def r2_per_param(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    r2 = r2_score(y_true, y_pred, multioutput="raw_values")
    out = {f"R2_{n}": float(v) for n, v in zip(C.PARAM_NAMES, r2)}
    out["R2_mean"] = float(r2.mean())
    return out


def classif_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                macro_F1=float(f1_score(y_true, y_pred, average="macro")))


def recovered_fraction(score_X: float, score_A: float, score_B: float, min_gap: float = 0.02) -> float:
    """(score_X − score_B) / (score_A − score_B).  1 = toute la perte récupérée, 0 = rien.

    NaN si A−B < min_gap : la corruption ne coûte presque rien sur cette métrique,
    le ratio n'a alors pas de sens (bruit / ~0). À commenter dans le rapport (ex. Omega_b).
    """
    gap = score_A - score_B
    return float((score_X - score_B) / gap) if abs(gap) >= min_gap else float("nan")


# --------------------------------------------------------------------------- niveau données
def quijote_missing_errors(Pk_rec: np.ndarray, Pk_clean: np.ndarray, mask: np.ndarray,
                           idx: np.ndarray) -> dict:
    """Erreur sur log10 P(k), entrées manquantes uniquement, sur les spectres `idx` (test).

    Retourne les erreurs globales + les profils en fonction de k (pour la figure exigée).
    """
    e = np.log10(Pk_rec[idx]) - np.log10(Pk_clean[idx])
    m = mask[idx]
    e_m = np.where(m, e, np.nan)
    return dict(
        MAE_log10P=float(np.nanmean(np.abs(e_m))),
        RMSE_log10P=float(np.sqrt(np.nanmean(e_m ** 2))),
        bias_log10P=float(np.nanmean(e_m)),
        mae_vs_k=np.nanmean(np.abs(e_m), axis=0),     # (500,)
        rmse_vs_k=np.sqrt(np.nanmean(e_m ** 2, axis=0)),
    )


def blood_missing_errors(img_rec: np.ndarray, img_clean: np.ndarray, mask: np.ndarray) -> dict:
    """Erreurs pixel (échelle [0,1]) sur les pixels manquants, détaillées bloc central / pixels épars.

    Le bloc central est la composante connexe principale ; on l'approxime ici comme la boîte
    englobante des lignes/colonnes très majoritairement masquées.
    """
    x = img_rec.astype(np.float64) / 255.0
    y = img_clean.astype(np.float64) / 255.0
    d2 = ((x - y) ** 2).mean(-1)            # (N,H,W) moyenne sur canaux
    d1 = np.abs(x - y).mean(-1)
    mse = d2[mask].mean()
    out = dict(MAE_px=float(d1[mask].mean()), MSE_px=float(mse),
               PSNR_missing=float(10 * np.log10(1.0 / max(mse, 1e-12))))
    block = central_block_mask(mask)
    sparse = mask & ~block
    if block.any():
        out["MSE_block"] = float(d2[block].mean())
    if sparse.any():
        out["MSE_sparse"] = float(d2[sparse].mean())
    return out


def central_block_mask(mask: np.ndarray, thr: float = 0.9) -> np.ndarray:
    """Isole le bloc carré central (approximation suffisante pour séparer les deux sources d'erreur).

    Une ligne/colonne traverse le bloc si sa fraction masquée dépasse 0.4 (≈0.6 dans le bloc,
    ≈0.25 ailleurs avec les seuls pixels épars). Le bloc = boîte englobante de ces lignes × colonnes.
    """
    N, H, W = mask.shape
    out = np.zeros_like(mask)
    for i in range(N):
        m = mask[i]
        rows = m.mean(1) > 0.4
        cols = m.mean(0) > 0.4
        if rows.any() and cols.any():
            r0, r1 = np.where(rows)[0][[0, -1]]
            c0, c1 = np.where(cols)[0][[0, -1]]
            box = np.zeros_like(m)
            box[r0:r1 + 1, c0:c1 + 1] = True
            out[i] = box & m
    return out
