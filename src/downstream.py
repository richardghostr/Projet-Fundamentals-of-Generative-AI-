"""Modèles aval imposés par le sujet (architecture et hyperparamètres fixes) et leur entraînement.

Rien ici ne doit changer entre les configurations A/B/C/D/E : seules les données changent.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .utils import ensure_dir, get_device, set_seed


# =========================================================================== MLP Quijote
class QuijoteMLP(nn.Module):
    """500 → 256 → 128 → 5, ReLU."""

    def __init__(self, d_in: int = C.QUIJOTE_BINS, d_out: int = 5, hidden=C.MLP_CFG["hidden"]):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                 nn.Linear(h2, d_out))

    def forward(self, x):
        return self.net(x)


def train_mlp(X_tr, Y_tr, X_va, Y_va, seed: int = C.SEED, verbose: bool = False) -> QuijoteMLP:
    """MSE, Adam 1e-3, batch 64, 300 epochs, on garde le meilleur epoch (MSE de validation).

    X_* : entrées déjà prétraitées (DownstreamScaler.x) ; Y_* : cibles standardisées.
    """
    set_seed(seed)
    dev = get_device()
    cfg = C.MLP_CFG
    model = QuijoteMLP().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.as_tensor(X_tr), torch.as_tensor(Y_tr)),
                    batch_size=cfg["batch_size"], shuffle=True, generator=g)
    Xv, Yv = torch.as_tensor(X_va, device=dev), torch.as_tensor(Y_va, device=dev)
    best, best_state, best_ep = np.inf, None, -1
    for ep in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), Yv).item()
        if v < best:
            best, best_state, best_ep = v, copy.deepcopy(model.state_dict()), ep
        if verbose and (ep + 1) % 50 == 0:
            print(f"  epoch {ep + 1:3d}  val MSE {v:.4f}  (best {best:.4f} @ {best_ep + 1})")
    model.load_state_dict(best_state)
    model.best_epoch = best_ep + 1
    return model.cpu()


@torch.no_grad()
def predict_mlp(model: QuijoteMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


# =========================================================================== CNN BloodMNIST
class BloodCNN(nn.Module):
    """3 × [Conv3x3 → ReLU → MaxPool2] (32, 64, 128), puis Linear(128·8·8 → 8)."""

    def __init__(self, n_classes: int = 8, channels=C.CNN_CFG["channels"], res: int = C.BLOOD_RES):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        side = res // 2 ** len(channels)  # 64 → 8
        self.head = nn.Linear(channels[-1] * side * side, n_classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def _u8_nchw(images_uint8: np.ndarray) -> torch.Tensor:
    # stocké en uint8 (4× moins de RAM), converti en float [0,1] par batch
    return torch.from_numpy(np.ascontiguousarray(images_uint8)).permute(0, 3, 1, 2).contiguous()


def train_cnn(img_tr, y_tr, img_va, y_va, seed: int = C.SEED, verbose: bool = False) -> BloodCNN:
    """Cross-entropy, Adam 1e-3, batch 128, 15 epochs, meilleur epoch (accuracy de validation).

    img_* : uint8 (N,64,64,3) ; y_* : int (N,).
    """
    set_seed(seed)
    dev = get_device()
    cfg = C.CNN_CFG
    model = BloodCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(_u8_nchw(img_tr), torch.as_tensor(y_tr)),
                    batch_size=cfg["batch_size"], shuffle=True, generator=g)
    best, best_state, best_ep = -1.0, None, -1
    for ep in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev).float().div_(255.0), yb.to(dev)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        acc = (predict_cnn(model, img_va) == y_va).mean()
        if acc > best:
            best, best_state, best_ep = acc, copy.deepcopy(model.state_dict()), ep
        if verbose:
            print(f"  epoch {ep + 1:2d}  val acc {acc:.4f}  (best {best:.4f} @ {best_ep + 1})")
    model.load_state_dict(best_state)
    model.best_epoch = best_ep + 1
    return model.cpu()


@torch.no_grad()
def predict_cnn(model: BloodCNN, images_uint8: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    X = _u8_nchw(images_uint8)
    out = [model(X[i:i + batch_size].to(dev).float().div_(255.0)).argmax(1).cpu()
           for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()


# =========================================================================== cache des modèles
def cached(name: str, train_fn, model_cls, retrain: bool = False):
    """Entraîne une seule fois et met en cache (ex. le modèle « train clean » sert à A, B et D)."""
    path = Path(ensure_dir(C.MODELS_DIR)) / f"{name}.pt"
    if path.exists() and not retrain:
        ck = torch.load(path, map_location="cpu")
        m = model_cls()
        m.load_state_dict(ck["state"])
        m.best_epoch = ck["best_epoch"]
        return m
    m = train_fn()
    torch.save({"state": m.state_dict(), "best_epoch": m.best_epoch}, path)
    return m
