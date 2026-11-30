"""Boucle d'entraînement commune aux trois imputeurs génératifs.

Chaque imputeur implémente :
    train_step(x, obs)  → dict de pertes     (x : données avec 0 aux manquants ; obs : 1 = observé)
    impute(x, ctx)      → prédiction complète (même espace que x) à partir du contexte visible `ctx`

L'early stopping se fait sur une sonde de validation fixe : des entrées observées du split val,
cachées au modèle, dont on connaît la valeur. Aucune donnée propre n'est utilisée.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from ..utils import get_device, set_seed
from .common import augment, batches, fixed_probe, probe_mae


class BaseImputer:
    name = "base"

    def __init__(self, kind: str, seed: int = 42, device=None):
        assert kind in ("quijote", "blood")
        self.kind, self.seed = kind, seed
        self.device = device or get_device()
        set_seed(seed)
        self.history: list[dict] = []

    # ---- à implémenter
    def modules(self) -> dict[str, torch.nn.Module]:
        raise NotImplementedError

    def train_step(self, x, obs) -> dict:
        raise NotImplementedError

    @torch.no_grad()
    def impute(self, x, ctx, **kw) -> torch.Tensor:
        raise NotImplementedError

    # ---- commun
    def state(self):
        return {k: copy.deepcopy(m.state_dict()) for k, m in self.modules().items()}

    def load_state(self, st):
        for k, m in self.modules().items():
            m.load_state_dict(st[k])

    def train_mode(self, flag: bool):
        for m in self.modules().values():
            m.train(flag)

    @torch.no_grad()
    def impute_batched(self, x: torch.Tensor, ctx: torch.Tensor, bs: int = 256, **kw) -> torch.Tensor:
        self.train_mode(False)
        out = []
        for i in range(0, len(x), bs):
            p = self.impute(x[i:i + bs].to(self.device), ctx[i:i + bs].to(self.device), **kw)
            out.append(p.float().cpu())
        return torch.cat(out)

    def fit(self, x_tr, obs_tr, x_va, obs_va, epochs: int, batch_size: int, eval_every: int = 1,
            probe_n: int = 512, aug: bool = False, probe_kw: dict | None = None, verbose: bool = True):
        probe_kw = probe_kw or {}
        xv, ov = x_va[:probe_n], obs_va[:probe_n]
        ctx_v, tgt_v = fixed_probe(ov, self.kind)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, t0 = np.inf, None, time.time()
        for ep in range(1, epochs + 1):
            self.train_mode(True)
            logs = []
            for idx in batches(len(x_tr), batch_size, generator=g):
                x, o = x_tr[idx].to(self.device), obs_tr[idx].to(self.device)
                if aug:
                    x, o = augment(x, o)
                logs.append(self.train_step(x, o))
            if ep % eval_every == 0 or ep == epochs:
                pred = self.impute_batched(xv * ctx_v, ctx_v, **probe_kw)
                mae = probe_mae(pred, xv, tgt_v)
                rec = {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}
                rec.update(epoch=ep, probe_mae=mae, time_s=round(time.time() - t0, 1))
                self.history.append(rec)
                if mae < best:
                    best, best_state, self.best_epoch = mae, self.state(), ep
                if verbose:
                    losses = " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k not in ("epoch", "probe_mae", "time_s"))
                    print(f"[{self.name}/{self.kind}] ep {ep:4d} | {losses} | probe MAE {mae:.4f} "
                          f"(best {best:.4f} @ {self.best_epoch}) | {rec['time_s']:.0f}s", flush=True)
        self.load_state(best_state)
        self.best_probe_mae = best
        return self
