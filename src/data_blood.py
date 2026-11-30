"""Chargement de BloodMNIST 64×64 (splits officiels train / val / test)."""
from __future__ import annotations

import numpy as np

from . import config as C


def load_blood_corrupted() -> dict[str, dict]:
    """Données autorisées pour l'entraînement des reconstructions.

    {split: {images uint8 (N,H,W,3) manquants=0, mask bool (N,H,W) True=manquant, labels (N,)}}
    """
    d = np.load(C.DATA_DIR / C.BLOOD_CORRUPTED)
    return {s: dict(images=d[f"{s}_images"], mask=d[f"{s}_mask"].astype(bool),
                    labels=d[f"{s}_labels"].ravel().astype(np.int64))
            for s in C.SPLITS}


def load_blood_clean_for_eval() -> dict[str, dict]:
    """Données propres : réservées à l'évaluation et aux configs A, B, D, jamais à une reconstruction."""
    d = np.load(C.DATA_DIR / C.BLOOD_CLEAN)
    return {s: dict(images=d[f"{s}_images"], labels=d[f"{s}_labels"].ravel().astype(np.int64))
            for s in C.SPLITS}

