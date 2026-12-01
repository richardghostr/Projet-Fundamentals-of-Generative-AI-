"""Génère les tableaux LaTeX et les chiffres de référence du rapport à partir de results/tables/*.csv,
puis compile les deux versions du rapport en PDF : report/rapport.tex (français) et report/report_en.tex (anglais).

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
# Textes des tableaux dans chaque langue ; le suffixe sert aux noms de fichiers générés (tab_quijote.tex, tab_quijote_en.tex)
LANG = {
    "fr": dict(suffix="", mean="Moyenne", method="Méthode", data="Données", model="Modèle", best="Meilleur epoch",
               probe="MAE sonde (val)", time="Durée (min)", block="MSE bloc", sparse="MSE épars", tex="rapport"),
    "en": dict(suffix="_en", mean="Mean", method="Method", data="Data", model="Model", best="Best epoch",
               probe="Probe MAE (val)", time="Time (min)", block="MSE block", sparse="MSE sparse", tex="report_en"),
}
LABEL = dict(knn="KNN", interp="Interpolation", inpaint_telea="Inpainting Telea",
             inpaint_ns="Inpainting NS", vae="VAE", gain="GAIN (GAN)", diffusion="Diffusion")
BASE_Q, BASE_B, GENS = ["mean", "knn", "interp"], ["mean", "inpaint_telea", "inpaint_ns"], ["vae", "gain", "diffusion"]
PNAME = dict(Omega_m=r"$\Omega_m$", Omega_b=r"$\Omega_b$", h=r"$h$", n_s=r"$n_s$", sigma_8=r"$\sigma_8$")


def f(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def lab(m, L):
    return L["mean"] if m == "mean" else LABEL.get(m, m.replace("_", r"\_"))


def order(methods, base):
    return [m for m in base + GENS if m in methods] + sorted(set(methods) - set(base) - set(GENS))


# ---------------------------------------------------------------------------- tableaux
def table_quijote(df, L):
    p = [f"R2_{n}" for n in C.PARAM_NAMES]
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             f"Config & {L['method']} & " + " & ".join(PNAME[n] for n in C.PARAM_NAMES)
             + r" & $\bar R^2$ & Frac. & MAE$_{\log P}$ \\", r"\midrule"]
    for _, r in df[df.method == "-"].iterrows():
        lines.append(f"{r.config} & -- & " + " & ".join(f(r[c]) for c in p) + f" & {f(r.R2_mean)} & -- & -- \\\\")
    for cfg in ("D", "E"):
        lines.append(r"\midrule")
        d = df[df.config == cfg].set_index("method")
        for m in order(list(d.index), BASE_Q):
            r = d.loc[m]
            lines.append(f"{cfg} & {lab(m, L)} & " + " & ".join(f(r[c]) for c in p)
                         + f" & {f(r.R2_mean)} & {f(r.frac_R2_mean, 2)} & {f(r.MAE_log10P, 4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_blood(df, L):
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             f"Config & {L['method']} & Acc. & Macro-F1 & Frac.(acc) & MAE px & PSNR & {L['block']} & {L['sparse']} \\\\",
             r"\midrule"]
    for _, r in df[df.method == "-"].iterrows():
        lines.append(f"{r.config} & -- & {f(r.accuracy)} & {f(r.macro_F1)} & -- & -- & -- & -- & -- \\\\")
    for cfg in ("D", "E"):
        lines.append(r"\midrule")
        d = df[df.config == cfg].set_index("method")
        for m in order(list(d.index), BASE_B):
            r = d.loc[m]
            lines.append(f"{cfg} & {lab(m, L)} & {f(r.accuracy)} & {f(r.macro_F1)} & {f(r.frac_accuracy, 2)} & "
                         f"{f(r.MAE_px, 4)} & {f(r.PSNR_missing, 1)} & {f(r.get('MSE_block'), 4)} & "
                         f"{f(r.get('MSE_sparse'), 4)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_gen_training(L):
    rows = [r"\begin{tabular}{llrrr}", r"\toprule",
            f"{L['data']} & {L['model']} & {L['best']} & {L['probe']} & {L['time']} \\\\", r"\midrule"]
    for ds in ("quijote", "blood"):
        for m in GENS:
            p = C.TABLES_DIR / f"gen_history_{ds}_{m}.json"
            if p.exists():
                h = json.load(open(p, encoding="utf-8"))
                rows.append(f"{'P(k)' if ds == 'quijote' else 'BloodMNIST'} & {lab(m, L)} & {h['best_epoch']} & "
                            f"{f(h['best_probe_mae'], 4)} & {h['minutes']} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


# ---------------------------------------------------------------------------- chiffres de référence
def facts(dq, db, lang):
    """Scores des configurations A, B, C (R² moyen pour Quijote, accuracy pour les images)."""
    F = {}
    for key, df, score in (("Q", dq, "R2_mean"), ("B", db, "accuracy")):
        for cfg in "ABC":
            v = f(float(df[(df.config == cfg) & (df.method == "-")][score].iloc[0]))
            F[f"{key}{cfg}"] = v.replace(".", "{,}") if lang == "fr" else v   # virgule décimale en français
    return F


def write_facts(F, L):
    lines = ["% Généré par scripts/build_report.py, ne pas modifier à la main"]
    lines += [f"\\newcommand{{\\fact{k}}}{{{v}}}" for k, v in F.items()]
    (GEN / f"facts{L['suffix']}.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    dq = pd.read_csv(C.TABLES_DIR / "quijote_results.csv")
    db = pd.read_csv(C.TABLES_DIR / f"{C.DS_BLOOD}_results.csv")
    for lang, L in LANG.items():
        sx = L["suffix"]
        (GEN / f"tab_quijote{sx}.tex").write_text(table_quijote(dq, L), encoding="utf-8")
        (GEN / f"tab_blood{sx}.tex").write_text(table_blood(db, L), encoding="utf-8")
        (GEN / f"tab_gen{sx}.tex").write_text(table_gen_training(L), encoding="utf-8")
        write_facts(facts(dq, db, lang), L)
    # figures : copie locale pour que le .tex soit autonome
    figs = REPORT / "figures"
    figs.mkdir(exist_ok=True)
    for p in C.FIG_DIR.glob("*.png"):
        shutil.copy(p, figs / p.name)
    if not a.no_pdf:
        for L in LANG.values():
            for _ in range(2):
                r = subprocess.run(["xelatex", "-interaction=nonstopmode", f"{L['tex']}.tex"], cwd=REPORT,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
            print("PDF :", REPORT / f"{L['tex']}.pdf" if r.returncode == 0 else f"échec, voir report/{L['tex']}.log")
