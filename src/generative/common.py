"""Briques partagées par VAE / GAN / diffusion pour apprendre SANS données propres.

Conventions (différentes du fichier de données, pour éviter les confusions) :
    obs = 1.0 là où la valeur est observée, 0.0 là où elle manque (obs = ~mask)
Toutes les pertes sont calculées sur des entrées observées, jamais ailleurs.

Voir docs/strategie_generative.md pour la justification mathématique.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import config as C
from ..data_quijote import CorruptedScaler, get_quijote_split, load_quijote_corrupted
from ..data_blood import load_blood_corrupted


# --------------------------------------------------------------------------- pertes masquées
def masked_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Σ w·(pred−target)² / Σ w  — `weight` ∈ {0,1}, même forme (ou diffusable)."""
    weight = weight.expand_as(pred)
    return ((pred - target) ** 2 * weight).sum() / weight.sum().clamp_min(1.0)


def random_block_mask(n: int, h: int, w: int, frac_range=(0.10, 0.27), device="cpu",
                      generator=None) -> torch.Tensor:
    """Blocs carrés aléatoires (1 = bloc), placés n'importe où dans l'image.

    On en a besoin pour BloodMNIST : le centre de l'image est presque toujours dans le bloc
    corrompu, donc jamais observé. On apprend à combler des blocs là où la vérité est connue
    (périphérie), et l'équivariance par translation des convolutions transfère au centre.
    """
    out = torch.zeros(n, 1, h, w, device=device)
    fr = torch.empty(n).uniform_(*frac_range, generator=generator)
    for i in range(n):
        side = max(2, int(round(float(fr[i].sqrt()) * h)))
        r0 = int(torch.randint(0, h - side + 1, (1,), generator=generator))
        c0 = int(torch.randint(0, w - side + 1, (1,), generator=generator))
        out[i, :, r0:r0 + side, c0:c0 + side] = 1.0
    return out


# --------------------------------------------------------------------------- tenseurs prêts
def quijote_tensors() -> dict:
    """z = log10 P(k) standardisé (statistiques du train corrompu), NaN remplacés par 0 ; obs ∈ {0, 1}.

    Renvoie aussi le scaler pour revenir en P(k) physique et le split commun.
    Pour un modèle 1D (conv/U-Net 1D) : x = torch.stack([z, obs], 1) → (N, 2, 500).
    """
    d = load_quijote_corrupted()
    split = get_quijote_split()
    sc = CorruptedScaler.fit(d["Pk"][split["train"]])
    z = sc.to_z(d["Pk"])
    obs = (~np.isnan(z)).astype(np.float32)
    return dict(z=torch.tensor(np.nan_to_num(z, nan=0.0), dtype=torch.float32),
                obs=torch.tensor(obs), scaler=sc, split=split, k=d["k"])


def blood_tensors(range_: str = "0_1") -> dict:
    """{split: (x (N,3,H,W) float, obs (N,1,H,W))}. range_='-1_1' pour la diffusion (convention DDPM)."""
    out = {}
    for s, d in load_blood_corrupted().items():
        x = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).float() / 255.0
        if range_ == "-1_1":
            x = x * 2 - 1
        obs = torch.from_numpy(~d["mask"]).float()[:, None]
        out[s] = (x * obs, obs)  # valeurs manquantes à 0 exactement
    return out


def quijote_to_physical(z_pred: torch.Tensor | np.ndarray, scaler: CorruptedScaler) -> np.ndarray:
    if isinstance(z_pred, torch.Tensor):
        z_pred = z_pred.detach().cpu().numpy()
    return scaler.from_z(z_pred.astype(np.float64))


# --------------------------------------------------------------------------- masques cibles (auto-supervision)
def quijote_target_mask(obs: torch.Tensor, lo: float = 0.2, hi: float = 0.8, generator=None) -> torch.Tensor:
    """Stratégie « random » de CSDI : pour chaque spectre, une fraction ~U(lo, hi) des bins observés
    devient cible. Couvre à la fois les contextes riches et pauvres (à l'inférence : ~25 % des bins)."""
    r = torch.rand(obs.shape, generator=generator, device=obs.device)
    p = torch.empty(obs.shape[0], 1, device=obs.device).uniform_(lo, hi, generator=generator)
    return obs * (r < p).float()


def blood_target_mask(obs: torch.Tensor, generator=None) -> torch.Tensor:
    """Cibles = (bloc carré placé n'importe où ∪ pixels épars ~U(0, 0.25)) ∩ observé.
    Reproduit la structure de la corruption (bloc + épars) là où la vérité est connue."""
    n, _, h, w = obs.shape
    block = random_block_mask(n, h, w, device=obs.device, generator=generator)
    p = torch.empty(n, 1, 1, 1, device=obs.device).uniform_(0.0, 0.25, generator=generator)
    sparse = (torch.rand(obs.shape, generator=generator, device=obs.device) < p).float()
    return obs * torch.clamp(block + sparse, max=1.0)


def augment(x: torch.Tensor, *masks: torch.Tensor):
    """Rotations de 90° et flips (cellules sans orientation), appliqués en même temps à l'image et aux masques."""
    k = int(torch.randint(0, 4, (1,)))
    flip = bool(torch.randint(0, 2, (1,)))
    def f(t):
        t = torch.rot90(t, k, dims=(-2, -1))
        return torch.flip(t, dims=(-1,)) if flip else t
    return (f(x), *[f(m) for m in masks])


def fixed_probe(obs: torch.Tensor, kind: str, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
    """Sonde de validation fixe (même masque à chaque évaluation) : (ctx, tgt) avec ctx + tgt = obs.
    Sert à l'early stopping et au choix des hyperparamètres sans données propres."""
    g = torch.Generator().manual_seed(seed)
    tgt = quijote_target_mask(obs, 0.2, 0.2, g) if kind == "quijote" else blood_target_mask(obs, g)
    return obs - tgt, tgt


def probe_mae(pred: torch.Tensor, x: torch.Tensor, tgt: torch.Tensor) -> float:
    """MAE sur les entrées cibles (observées mais cachées au modèle)."""
    tgt = tgt.expand_as(pred)
    return float(((pred - x).abs() * tgt).sum() / tgt.sum().clamp_min(1))


class EMA:
    """Moyenne exponentielle des poids (standard en diffusion : échantillons nettement meilleurs)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        import copy
        self.decay, self.n, self.shadow = decay, 0, copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))   # warm-up : suit vite le modèle au début
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


def batches(n: int, bs: int, shuffle: bool = True, generator=None):
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]
