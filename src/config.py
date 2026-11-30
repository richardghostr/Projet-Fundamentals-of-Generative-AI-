"""Chemins, constantes et hyperparamètres imposés par le sujet (Track 1).

Toutes les valeurs « imposées » viennent du PDF track1_corrupted_data.pdf, section 3.
Ne pas les modifier : seules les données doivent changer d'une expérience à l'autre.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Les .npz du SharePoint vont dans data/ (ignoré par git). Surchargeable : GENAI_DATA_DIR=/autre/chemin
DATA_DIR = Path(os.environ.get("GENAI_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("GENAI_RESULTS_DIR", ROOT / "results"))

SPLITS_DIR = RESULTS_DIR / "splits"
RECON_DIR = RESULTS_DIR / "recon"          # reconstructions : results/recon/<dataset>/<method>.npz
MODELS_DIR = RESULTS_DIR / "models"        # poids des modèles aval mis en cache (A/B/D partagent le même)
TABLES_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"

SEED = 42

# ---------------- Quijote P(k) ----------------
QUIJOTE_CORRUPTED = "quijote_pk_corrupted.npz"
QUIJOTE_CLEAN = "quijote_pk_clean.npz"
QUIJOTE_N = 2000
QUIJOTE_BINS = 500
QUIJOTE_SPLIT = (1600, 200, 200)
PARAM_NAMES = ["Omega_m", "Omega_b", "h", "n_s", "sigma_8"]

MLP_CFG = dict(hidden=(256, 128), lr=1e-3, batch_size=64, epochs=300)

# ---------------- BloodMNIST ----------------
BLOOD_RES = 64
BLOOD_CORRUPTED = f"bloodmnist_{BLOOD_RES}_corrupted_b23-27c.npz"
BLOOD_CLEAN = f"bloodmnist_{BLOOD_RES}.npz"
BLOOD_CLASSES = ["basophil", "eosinophil", "erythroblast", "immature_gran.",
                 "lymphocyte", "monocyte", "neutrophil", "platelet"]
SPLITS = ("train", "val", "test")

CNN_CFG = dict(channels=(32, 64, 128), lr=1e-3, batch_size=128, epochs=15)

# Noms de datasets utilisés dans results/recon/<dataset>/
DS_QUIJOTE = "quijote"
DS_BLOOD = f"blood{BLOOD_RES}"
