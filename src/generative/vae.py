"""VAE à ELBO masqué (Partial-VAE / MIWAE) — voir docs/strategie_generative.md §1.

    L = E_q[ Σ_j obs_j (x_j − f(z)_j)² / 2σ² ] + β KL(q(z | x_ctx, ctx) ‖ N(0, I))

- l'encodeur reçoit [x ⊙ ctx, ctx] (le masque en entrée : un 0 manquant ≠ un vrai 0) ;
- ctx = obs privé de cibles cachées (auto-supervision) ; la perte porte sur toutes les valeurs observées ;
- imputation : décodage de la moyenne du postérieur μ(x_obs, obs).
"""
from __future__ import annotations

import torch
from torch import nn

from .base import BaseImputer
from .common import blood_target_mask, quijote_target_mask
from .nets import ConvDecoder, ConvEncoder, mlp


class MLPVAE(nn.Module):
    def __init__(self, d=500, zdim=16, h=(512, 256)):
        super().__init__()
        self.enc = mlp([2 * d, *h, 2 * zdim])
        self.dec = mlp([zdim, *h[::-1], d])

    def encode(self, x, ctx):
        return self.enc(torch.cat([x * ctx, ctx], 1)).chunk(2, dim=1)

    def decode(self, z):
        return self.dec(z)


class ConvVAE(nn.Module):
    def __init__(self, zdim=128):
        super().__init__()
        self.enc = ConvEncoder(4, zdim)
        self.dec = ConvDecoder(zdim, 3)

    def encode(self, x, ctx):
        return self.enc(torch.cat([x * ctx, ctx], 1))

    def decode(self, z):
        return torch.sigmoid(self.dec(z))


class VAEImputer(BaseImputer):
    name = "vae"

    def __init__(self, kind, zdim=None, beta=1.0, sigma=0.1, lr=1e-3, **kw):
        super().__init__(kind, **kw)
        self.net = (MLPVAE(zdim=zdim or 16) if kind == "quijote" else ConvVAE(zdim or 128)).to(self.device)
        self.beta, self.s2 = beta, sigma ** 2
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def modules(self):
        return {"net": self.net}

    def train_step(self, x, obs):
        tgt = quijote_target_mask(obs) if self.kind == "quijote" else blood_target_mask(obs)
        ctx = obs - tgt
        mu, lv = self.net.encode(x, ctx)
        lv = lv.clamp(-10, 10)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()          # reparamétrisation
        xh = self.net.decode(z)
        w = obs.expand_as(xh)
        rec = (((xh - x) ** 2) * w).flatten(1).sum(1) / (2 * self.s2)   # vraisemblance des seules entrées observées
        kl = 0.5 * (lv.exp() + mu ** 2 - 1 - lv).sum(1)
        d = x[0].numel()
        loss = (rec + self.beta * kl).mean() / d                  # même optimum, gradients à l'échelle
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return dict(rec=rec.mean().item() / d, kl=kl.mean().item())

    @torch.no_grad()
    def impute(self, x, ctx, **kw):
        mu, _ = self.net.encode(x, ctx)
        return self.net.decode(mu)
