"""Diffusion conditionnelle à masques auto-supervisés (type CSDI, Tashiro et al. 2021) —
voir docs/strategie_generative.md §3.

Entraînement (aucune donnée propre) :
    obs = ctx + tgt  (tgt : entrées observées cachées au réseau)
    x_t = √ᾱ_t x + √(1−ᾱ_t) ε
    x̂₀ = f_θ([x_t ⊙ (1−ctx), x ⊙ ctx, ctx (, log k)], t)       (pred="x0", choix retenu)
    L = ‖ tgt ⊙ (x − x̂₀) ‖² / ‖tgt‖₁                      (perte de diffusion restreinte aux cibles connues)
    pred="eps" : variante DDPM classique (prédiction du bruit), ~5× plus lente à converger sur P(k).
Inférence : ctx = obs (tout l'observé), on débruite tout le reste avec DDIM (L4 diapo 73),
S échantillons → médiane (estimation ponctuelle) + écart-type (carte d'incertitude).
"""
from __future__ import annotations

import numpy as np
import torch

from .base import BaseImputer
from .common import EMA, blood_target_mask, masked_mse, quijote_target_mask
from .nets import DilatedResNet1d, UNet2d


class DiffusionImputer(BaseImputer):
    name = "diffusion"

    def __init__(self, kind, T=None, beta_end=None, lr=2e-4, ema_decay=0.999, k=None,
                 ch=None, amp=True, pred="x0", **kw):
        super().__init__(kind, **kw)
        self.pred = pred      # "eps" (DDPM classique) ou "x0" (le réseau prédit directement la donnée propre)
        if kind == "quijote":
            self.T = T or 200
            beta_end = beta_end or 0.05
            self.net = DilatedResNet1d(4, 1, ch=ch or 64).to(self.device)
            lk = np.log10(k) if k is not None else np.linspace(-2, 0.5, 500)
            lk = (lk - lk.mean()) / lk.std()
            self.logk = torch.tensor(lk, dtype=torch.float32, device=self.device)[None, None]
        else:
            self.T = T or 1000
            beta_end = beta_end or 0.02
            self.net = UNet2d(7, 3, ch=ch or (64, 128, 256), time=True, attn=True, dropout=0.1).to(self.device)
        betas = torch.linspace(1e-4, beta_end, self.T, dtype=torch.float64)
        self.ab = torch.cumprod(1 - betas, 0).float().to(self.device)       # ᾱ_t
        self.ema = EMA(self.net, ema_decay)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.amp = amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.clip = 1.0 if kind == "blood" else 6.0

    def modules(self):
        return {"net": self.net, "ema": self.ema.shadow}

    # ---- entrée du réseau : 1D → (B, C, 500) ; 2D → (B, 7, H, W)
    def _inp(self, xt, x, ctx):
        if self.kind == "quijote":
            chans = torch.stack([xt * (1 - ctx), x * ctx, ctx], 1)            # (B, 3, 500)
            return torch.cat([chans, self.logk.expand(xt.shape[0], 1, -1)], 1)  # + log k → (B, 4, 500)
        return torch.cat([xt * (1 - ctx), x * ctx, ctx], 1)

    def _eps(self, net, xt, x, ctx, t):
        out = net(self._inp(xt, x, ctx), t)
        return out[:, 0] if self.kind == "quijote" else out

    def train_step(self, x, obs):
        tgt = quijote_target_mask(obs) if self.kind == "quijote" else blood_target_mask(obs)
        ctx = obs - tgt
        t = torch.randint(0, self.T, (x.shape[0],), device=self.device)
        ab = self.ab[t].view(-1, *[1] * (x.dim() - 1))
        eps = torch.randn_like(x)
        xt = ab.sqrt() * x + (1 - ab).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            pred = self._eps(self.net, xt, x, ctx, t)
        loss = masked_mse(pred.float(), eps if self.pred == "eps" else x, tgt)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.ema.update(self.net)
        return dict(loss=loss.item())

    @torch.no_grad()
    def sample(self, x, ctx, steps=50, n_samples=1, return_std=False, traj=None):
        """DDIM (η = 0) avec le réseau EMA. Les entrées de contexte restent fixées.
        `traj` (liste) : reçoit (t, x̂₀) à chaque pas du premier échantillon (visualisation du débruitage)."""
        net = self.ema.shadow
        seq = np.linspace(0, self.T - 1, steps).round().astype(int)
        outs = []
        for _ in range(n_samples):
            xt = torch.randn_like(x)
            x0 = xt
            for i in range(len(seq) - 1, -1, -1):
                t = torch.full((x.shape[0],), int(seq[i]), device=self.device, dtype=torch.long)
                ab = self.ab[seq[i]]
                ab_prev = self.ab[seq[i - 1]] if i > 0 else torch.tensor(1.0, device=self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    out = self._eps(net, xt, x, ctx, t).float()
                x0 = out if self.pred == "x0" else (xt - (1 - ab).sqrt() * out) / ab.sqrt()
                x0 = x0.clamp(-self.clip, self.clip)
                eps = (xt - ab.sqrt() * x0) / (1 - ab).sqrt()          # cohérent avec x0 clampé
                xt = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
                if traj is not None and not outs:
                    traj.append((int(seq[i]), x0.detach().cpu().clone()))
            outs.append(x0)
        s = torch.stack(outs)
        med = s.median(0).values if n_samples > 2 else s.mean(0)
        return (med, s.std(0)) if return_std else med

    @torch.no_grad()
    def impute(self, x, ctx, steps=50, n_samples=1, **kw):
        return self.sample(x, ctx, steps=steps, n_samples=n_samples)
