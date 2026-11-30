"""Figure de grille d'images partagée (propre / corrompue / reconstructions)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from .utils import ensure_dir


def plot_blood_grid(clean, corr, recons: dict[str, np.ndarray], idx, name="blood_grid"):
    """Grille : lignes = propre / corrompue / une ligne par méthode ; colonnes = images `idx`."""
    rows = [("propre", clean), ("corrompue", corr)] + list(recons.items())
    fig, axes = plt.subplots(len(rows), len(idx), figsize=(1.6 * len(idx), 1.7 * len(rows)))
    for r, (lab, imgs) in enumerate(rows):
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(imgs[i]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if c == 0:
                ax.set_ylabel(lab, fontsize=9)
    fig.savefig(ensure_dir(C.FIG_DIR) / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig
