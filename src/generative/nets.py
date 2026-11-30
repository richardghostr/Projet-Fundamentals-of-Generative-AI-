"""Briques de réseaux partagées : MLP, encodeur/décodeur conv, U-Net 2D (avec ou sans pas de temps),
ResNet 1D dilaté (diffusion sur P(k)), embedding sinusoïdal du pas de temps (L4 diapo 72)."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def mlp(sizes, act=nn.SiLU, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """e_{2i}(t) = sin(t / 10000^{2i/d}), e_{2i+1}(t) = cos(...)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class TimeMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, 4 * dim))

    def forward(self, t):
        return self.net(timestep_embedding(t, self.dim))


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


# =========================================================================== U-Net 2D
class ResBlock2d(nn.Module):
    def __init__(self, cin, cout, tdim=None, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout) if tdim else None
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None and temb is not None:
            h = h + self.t(temb)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn2d(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = _gn(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.n(x).flatten(2).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.transpose(1, 2).reshape(B, C, H, W)


class UNet2d(nn.Module):
    """U-Net (L4 diapo 71) : encodeur conv + downsampling, décodeur upsampling, skip connections.
    `time=True` → conditionnement sur le pas de diffusion t (diffusion) ; sinon réseau classique (GAIN)."""

    def __init__(self, cin, cout, ch=(64, 128, 256), time=False, attn=True, dropout=0.0):
        super().__init__()
        tdim = 4 * ch[0] if time else None
        self.temb = TimeMLP(ch[0]) if time else None
        self.inc = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.down, self.ds = nn.ModuleList(), nn.ModuleList()
        c, skips = ch[0], []
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock2d(c, co, tdim, dropout), ResBlock2d(co, co, tdim, dropout)]))
            skips.append(co)
            c = co
            self.ds.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
        self.mid1, self.mid2 = ResBlock2d(c, c, tdim), ResBlock2d(c, c, tdim)
        self.mid_attn = Attn2d(c) if attn else nn.Identity()
        self.up, self.us = nn.ModuleList(), nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            self.up.append(nn.ModuleList([ResBlock2d(c + skips[i], co, tdim, dropout), ResBlock2d(co, co, tdim, dropout)]))
            c = co
            self.us.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))

    def forward(self, x, t=None):
        temb = self.temb(t) if self.temb is not None else None
        h, hs = self.inc(x), []
        for (r1, r2), ds in zip(self.down, self.ds):
            h = r2(r1(h, temb), temb)
            hs.append(h)
            h = ds(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for (r1, r2), us in zip(self.up, self.us):
            h = torch.cat([h, hs.pop()], 1)
            h = us(r2(r1(h, temb), temb))
        return self.out(h)


# =========================================================================== ResNet 1D dilaté
class ResBlock1d(nn.Module):
    def __init__(self, c, dilation, tdim=None):
        super().__init__()
        self.n1, self.c1 = _gn(c), nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.n2, self.c2 = _gn(c), nn.Conv1d(c, c, 3, padding=1)
        self.t = nn.Linear(tdim, c) if tdim else None

    def forward(self, x, temb=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None and temb is not None:
            h = h + self.t(temb)[:, :, None]
        return x + self.c2(F.silu(self.n2(h)))


class DilatedResNet1d(nn.Module):
    """Séquence des 500 bins (ordonnés en k). Dilatations 1..64 répétées : champ réceptif > 500 bins,
    donc chaque bin voit tout le spectre (forme globale) ET ses voisins (régularité locale)."""

    def __init__(self, cin, cout, ch=64, dilations=(1, 2, 4, 8, 16, 32, 64) * 2, time=True):
        super().__init__()
        tdim = 4 * ch if time else None
        self.temb = TimeMLP(ch) if time else None
        self.inc = nn.Conv1d(cin, ch, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock1d(ch, d, tdim) for d in dilations])
        self.out = nn.Sequential(_gn(ch), nn.SiLU(), nn.Conv1d(ch, cout, 3, padding=1))

    def forward(self, x, t=None):
        temb = self.temb(t) if self.temb is not None else None
        h = self.inc(x)
        for b in self.blocks:
            h = b(h, temb)
        return self.out(h)


# =========================================================================== VAE conv (images)
class ConvEncoder(nn.Module):
    """(B, cin, 64, 64) → (μ, log σ²) ∈ R^{zdim}. 64→32→16→8→4."""

    def __init__(self, cin, zdim, ch=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], cin
        for co in ch:
            layers += [nn.Conv2d(c, co, 4, stride=2, padding=1), nn.BatchNorm2d(co), nn.LeakyReLU(0.2)]
            c = co
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(c * 4 * 4, 2 * zdim)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1)).chunk(2, dim=1)


class ConvDecoder(nn.Module):
    """z → (B, cout, 64, 64) via convolutions transposées (L1 diapo 52)."""

    def __init__(self, zdim, cout=3, ch=(256, 128, 64, 32)):
        super().__init__()
        self.ch0 = ch[0]
        self.fc = nn.Linear(zdim, ch[0] * 4 * 4)
        layers, c = [], ch[0]
        for co in ch[1:]:
            layers += [nn.ConvTranspose2d(c, co, 4, stride=2, padding=1), nn.BatchNorm2d(co), nn.LeakyReLU(0.2)]
            c = co
        layers += [nn.ConvTranspose2d(c, cout, 4, stride=2, padding=1)]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, self.ch0, 4, 4))
