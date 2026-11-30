"""Chargement, split et prétraitement de Quijote P(k).

On utilise volontairement deux normalisations différentes :

1. `DownstreamScaler` : celle du MLP aval, imposée par le sujet
   (« log10 P(k) standardised per bin (statistics of the clean training set),
   missing bins set to 0 after standardisation »). Elle n'intervient que dans le
   modèle aval, jamais dans la reconstruction, donc rien ne fuit vers les méthodes de reconstruction.

2. `CorruptedScaler` : celle de toutes les méthodes de reconstruction
   (baselines + VAE/GAN/diffusion). Statistiques calculées avec nanmean/nanstd sur
   le train corrompu uniquement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C
from .utils import ensure_dir


# --------------------------------------------------------------------------- chargement
def load_quijote_corrupted() -> dict:
    """Données autorisées pour l'entraînement des reconstructions.

    Retourne k (500,), Pk (2000,500) avec NaN, mask (2000,500) bool True=manquant, params (2000,5).
    """
    d = np.load(C.DATA_DIR / C.QUIJOTE_CORRUPTED)
    Pk = d["Pk"].astype(np.float64)
    return dict(k=d["k"].astype(np.float64), Pk=Pk, mask=np.isnan(Pk),
                params=d["params"].astype(np.float64), n_removed=d["n_removed"])


def load_quijote_clean_for_eval() -> dict:
    """Données propres : réservées à l'évaluation et aux configs A, B, D, jamais à une reconstruction."""
    d = np.load(C.DATA_DIR / C.QUIJOTE_CLEAN)
    return dict(k=d["k"].astype(np.float64), Pk=d["Pk"].astype(np.float64),
                params=d["params"].astype(np.float64))


# --------------------------------------------------------------------------- split
def get_quijote_split(seed: int = C.SEED) -> dict[str, np.ndarray]:
    """Split 1600/200/200 figé et partagé par toute l'équipe (sauvé dans results/splits/)."""
    path = C.SPLITS_DIR / "quijote_split.npz"
    if path.exists():
        s = np.load(path)
        return {k: s[k] for k in C.SPLITS}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(C.QUIJOTE_N)
    n_tr, n_va, _ = C.QUIJOTE_SPLIT
    split = dict(train=np.sort(perm[:n_tr]), val=np.sort(perm[n_tr:n_tr + n_va]),
                 test=np.sort(perm[n_tr + n_va:]))
    ensure_dir(C.SPLITS_DIR)
    np.savez(path, **split)
    return split


# --------------------------------------------------------------------------- normalisations
@dataclass
class DownstreamScaler:
    """Normalisation imposée du MLP aval (statistiques du train propre)."""
    mu: np.ndarray
    sd: np.ndarray
    y_mu: np.ndarray
    y_sd: np.ndarray

    @classmethod
    def fit(cls, Pk_clean_train: np.ndarray, params_train: np.ndarray) -> "DownstreamScaler":
        logP = np.log10(Pk_clean_train)
        return cls(logP.mean(0), logP.std(0) + 1e-12, params_train.mean(0), params_train.std(0))

    def x(self, Pk: np.ndarray) -> np.ndarray:
        """P(k) physique (NaN autorisés) → entrée MLP ; NaN → 0 après standardisation."""
        z = (np.log10(Pk) - self.mu) / self.sd
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def y(self, params: np.ndarray) -> np.ndarray:
        return ((params - self.y_mu) / self.y_sd).astype(np.float32)

    def y_inv(self, y_std: np.ndarray) -> np.ndarray:
        return y_std * self.y_sd + self.y_mu


@dataclass
class CorruptedScaler:
    """Normalisation des méthodes de reconstruction : statistiques du train corrompu, NaN ignorés."""
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, Pk_corr_train: np.ndarray) -> "CorruptedScaler":
        logP = np.log10(Pk_corr_train)
        mu, sd = np.nanmean(logP, 0), np.nanstd(logP, 0)
        # si un bin n'est jamais observé dans le train (très peu probable), on prend la moyenne globale
        mu = np.where(np.isnan(mu), np.nanmean(mu), mu)
        sd = np.where(np.isnan(sd) | (sd < 1e-8), np.nanmean(sd), sd)
        return cls(mu, sd)

    def to_z(self, Pk: np.ndarray) -> np.ndarray:
        """P(k) → log10 standardisé (NaN conservés)."""
        return (np.log10(Pk) - self.mu) / self.sd

    def from_z(self, z: np.ndarray) -> np.ndarray:
        return 10 ** (z * self.sd + self.mu)
