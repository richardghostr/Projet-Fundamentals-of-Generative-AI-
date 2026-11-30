"""GAIN — Generative Adversarial Imputation Nets (Yoon et al., ICML 2018), voir docs/strategie_generative.md §2.

G : (x̃ = ctx⊙x + (1−ctx)⊙η, ctx) → x̄          x̂ = ctx⊙x + (1−ctx)⊙x̄
D : (x̂, h) → probabilité, pour chaque entrée, que la valeur soit réelle (∈ ctx)
hint h = b⊙ctx + ½(1−b), b ~ Bernoulli(hint_rate) ; pertes calculées là où b = 0.

L_D = BCE(D(x̂, h), ctx)
L_G = −E[(1−ctx) log D(x̂, h)] + α · MSE masquée sur tout l'observé (contexte + cibles cachées)

Extension auto-supervisée : ctx = obs privé de cibles (blocs/pixels pour les images) → G est aussi
supervisé là où il doit imaginer, pas seulement poussé par D.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import BaseImputer
from .common import blood_target_mask, masked_mse, quijote_target_mask
from .nets import UNet2d, mlp


class GAINImputer(BaseImputer):
    name = "gain"

    def __init__(self, kind, alpha=100.0, hint_rate=0.9, noise_sd=0.1, lr_g=2e-4, lr_d=2e-4, **kw):
        super().__init__(kind, **kw)
        if kind == "quijote":
            self.G = mlp([1000, 512, 512, 500]).to(self.device)
            self.D = mlp([1000, 512, 512, 500]).to(self.device)
        else:
            self.G = UNet2d(4, 3, ch=(32, 64, 128), attn=False).to(self.device)
            self.D = UNet2d(4, 1, ch=(32, 64, 128), attn=False).to(self.device)  # carte par pixel
        self.alpha, self.hint_rate, self.noise_sd = alpha, hint_rate, noise_sd
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=lr_g, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=lr_d, betas=(0.5, 0.999))
        # précision mixte (images) : ~2× plus rapide sur GPU, pertes calculées en float32
        self.amp = kind == "blood" and self.device.type == "cuda"
        self.sc_g = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.sc_d = torch.amp.GradScaler("cuda", enabled=self.amp)

    def modules(self):
        return {"G": self.G, "D": self.D}

    def _generate(self, x, ctx):
        eta = torch.randn_like(x) * self.noise_sd
        xin = ctx * x + (1 - ctx) * eta
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            g = self.G(torch.cat([xin, ctx], 1)).float()
        return torch.sigmoid(g) if self.kind == "blood" else g

    def train_step(self, x, obs):
        tgt = quijote_target_mask(obs) if self.kind == "quijote" else blood_target_mask(obs)
        ctx = obs - tgt
        g = self._generate(x, ctx)
        xh = ctx * x + (1 - ctx) * g
        b = (torch.rand_like(ctx) < self.hint_rate).float()
        h = b * ctx + 0.5 * (1 - b)
        w = 1 - b

        # --- discriminateur
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            logit = self.D(torch.cat([xh.detach(), h], 1)).float()
        loss_d = (F.binary_cross_entropy_with_logits(logit, ctx, reduction="none") * w).sum() / w.sum().clamp_min(1)
        self.opt_d.zero_grad(set_to_none=True)
        self.sc_d.scale(loss_d).backward()
        self.sc_d.step(self.opt_d)
        self.sc_d.update()

        # --- générateur
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            logit = self.D(torch.cat([xh, h], 1)).float()
        wg = (1 - ctx) * w
        adv = -(F.logsigmoid(logit) * wg).sum() / wg.sum().clamp_min(1)
        rec = masked_mse(g, x, obs)
        loss_g = adv + self.alpha * rec
        self.opt_g.zero_grad(set_to_none=True)
        self.sc_g.scale(loss_g).backward()
        self.sc_g.step(self.opt_g)
        self.sc_g.update()
        return dict(loss_d=loss_d.item(), adv=adv.item(), rec=rec.item())

    @torch.no_grad()
    def impute(self, x, ctx, **kw):
        return self._generate(x, ctx)
