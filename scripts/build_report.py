"""Génère les tableaux LaTeX et les chiffres de référence du rapport à partir de results/tables/*.csv,
puis compile report/rapport.tex en PDF (MiKTeX / TeX Live).

    python scripts/build_report.py          # tables + facts + PDF
    python scripts/build_report.py --no-pdf

Tous les chiffres du rapport viennent de ces fichiers : rien n'est recopié à la main.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402

REPORT = C.ROOT / "report"
GEN = REPORT / "generated"
LABEL = dict(mean="Moyenne", knn="KNN", interp="Interpolation", inpaint_telea="Inpainting Telea",
             inpaint_ns="Inpainting NS", vae="VAE", gain="GAIN (GAN)", diffusion="Diffusion")
BASE_Q, BASE_B, GENS = ["mean", "knn", "interp"], ["mean", "inpaint_telea", "inpaint_ns"], ["vae", "gain", "diffusion"]
PNAME = dict(Omega_m=r"$\Omega_m$", Omega_b=r"$\Omega_b$", h=r"$h$", n_s=r"$n_s$", sigma_8=r"$\sigma_8$")


def f(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def lab(m):
    return LABEL.get(m, m.replace("_", r"\_"))


def order(methods, base):
    return [m for m in base + GENS if m in methods] + sorted(set(methods) - set(base) - set(GENS))


# ---------------------------------------------------------------------------- tableaux
def table_quijote(df):
    p = [f"R2_{n}" for n in C.PARAM_NAMES]
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             "Config & Méthode & " + " & ".join(PNAME[n] for n in C.PARAM_NAMES)
             + r" & $\bar R^2$ & Frac. & MAE$_{\log P}$ \\", r"\midrule"]
    for _, r in df[df.method == "-"].iterrows():
        lines.append(f"{r.config} & -- & " + " & ".join(f(r[c]) for c in p) + f" & {f(r.R2_mean)} & -- & -- \\\\")
    for cfg in ("D", "E"):
        lines.append(r"\midrule")
        d = df[df.config == cfg].set_index("method")
        for m in order(list(d.index), BASE_Q):
            r = d.loc[m]
            lines.append(f"{cfg} & {lab(m)} & " + " & ".join(f(r[c]) for c in p)
                         + f" & {f(r.R2_mean)} & {f(r.frac_R2_mean, 2)} & {f(r.MAE_log10P, 4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_blood(df):
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Config & Méthode & Acc. & Macro-F1 & Frac.(acc) & MAE px & PSNR & MSE bloc & MSE épars \\",
             r"\midrule"]
    for _, r in df[df.method == "-"].iterrows():
        lines.append(f"{r.config} & -- & {f(r.accuracy)} & {f(r.macro_F1)} & -- & -- & -- & -- & -- \\\\")
    for cfg in ("D", "E"):
        lines.append(r"\midrule")
        d = df[df.config == cfg].set_index("method")
        for m in order(list(d.index), BASE_B):
            r = d.loc[m]
            lines.append(f"{cfg} & {lab(m)} & {f(r.accuracy)} & {f(r.macro_F1)} & {f(r.frac_accuracy, 2)} & "
                         f"{f(r.MAE_px, 4)} & {f(r.PSNR_missing, 1)} & {f(r.get('MSE_block'), 4)} & "
                         f"{f(r.get('MSE_sparse'), 4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_gen_training():
    rows = [r"\begin{tabular}{llrrr}", r"\toprule",
            r"Données & Modèle & Meilleur epoch & MAE sonde (val) & Durée (min) \\", r"\midrule"]
    for ds in ("quijote", "blood"):
        for m in GENS:
            p = C.TABLES_DIR / f"gen_history_{ds}_{m}.json"
            if p.exists():
                h = json.load(open(p, encoding="utf-8"))
                rows.append(f"{'P(k)' if ds == 'quijote' else 'BloodMNIST'} & {lab(m)} & {h['best_epoch']} & "
                            f"{f(h['best_probe_mae'], 4)} & {h['minutes']} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


# ---------------------------------------------------------------------------- chiffres de référence
def facts(dq, db):
    """Scores des configurations A, B, C (R² moyen pour Quijote, accuracy pour les images)."""
    F = {}
    for key, df, score in (("Q", dq, "R2_mean"), ("B", db, "accuracy")):
        for cfg in "ABC":
            F[f"{key}{cfg}"] = f(float(df[(df.config == cfg) & (df.method == "-")][score].iloc[0])).replace(".", "{,}")  # virgule décimale
    return F


def write_facts(F):
    lines = ["% Généré par scripts/build_report.py, ne pas modifier à la main"]
    lines += [f"\\newcommand{{\\fact{k}}}{{{v}}}" for k, v in F.items()]
    (GEN / "facts.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    dq = pd.read_csv(C.TABLES_DIR / "quijote_results.csv")
    db = pd.read_csv(C.TABLES_DIR / f"{C.DS_BLOOD}_results.csv")
    (GEN / "tab_quijote.tex").write_text(table_quijote(dq), encoding="utf-8")
    (GEN / "tab_blood.tex").write_text(table_blood(db), encoding="utf-8")
    (GEN / "tab_gen.tex").write_text(table_gen_training(), encoding="utf-8")
    F = facts(dq, db)
    write_facts(F)
    for k, v in F.items():
        print(f"  {k:16s} {v}")
    # figures : copie locale pour que le .tex soit autonome
    figs = REPORT / "figures"
    figs.mkdir(exist_ok=True)
    for p in C.FIG_DIR.glob("*.png"):
        shutil.copy(p, figs / p.name)
    if not a.no_pdf:
        for _ in range(2):
            r = subprocess.run(["xelatex", "-interaction=nonstopmode", "rapport.tex"], cwd=REPORT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("PDF :", REPORT / "rapport.pdf" if r.returncode == 0 else "échec, voir report/rapport.log")
