"""Exécute tout le projet en deux étapes, avec un journal par étape dans results/logs/ :

  1. notebook : exécute notebooks/projet_complet.ipynb (baselines, entraînements, évaluation, figures)
                et l'exporte en HTML avec ses sorties (livrable) dans results/notebooks_html/
  2. report   : génère tableaux + faits et compile report/rapport.pdf (scripts/build_report.py)

    python scripts/run_all.py                  # budgets complets (~3 h sur RTX 4050 portable)
    python scripts/run_all.py --preset quick   # test de la chaîne en quelques minutes
    python scripts/run_all.py --from report    # ne refaire que le rapport
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

PY = sys.executable
STEPS = ["notebook", "report"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["full", "quick"], default="full")
    ap.add_argument("--from", dest="start", choices=STEPS, default="notebook")
    a = ap.parse_args()

    missing = [f for f in (C.QUIJOTE_CORRUPTED, C.QUIJOTE_CLEAN, C.BLOOD_CORRUPTED, C.BLOOD_CLEAN)
               if not (C.DATA_DIR / f).exists()]
    if missing:
        sys.exit(f"Fichiers manquants dans {C.DATA_DIR} : {missing}\n→ les télécharger depuis le SharePoint du cours.")

    html_dir = C.RESULTS_DIR / "notebooks_html"
    cmds = {
        "notebook": [PY, "-m", "jupyter", "nbconvert", "--to", "html", "--execute",
                     "notebooks/projet_complet.ipynb", "--output-dir", str(html_dir),
                     "--ExecutePreprocessor.timeout=-1"],
        "report": [PY, "scripts/build_report.py"],
    }
    logs = C.RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", GENAI_PRESET=a.preset)
    t_all = time.time()
    for step in STEPS[STEPS.index(a.start):]:
        log = logs / f"{step}.log"
        print(f"[{time.strftime('%H:%M')}] {step} …  (journal : {log})", flush=True)
        t = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmds[step], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(f"        → {'OK' if r.returncode == 0 else 'ÉCHEC'} en {(time.time() - t) / 60:.1f} min", flush=True)
        if r.returncode != 0:
            print(open(log, encoding="utf-8", errors="replace").read()[-3000:])
            sys.exit(f"Arrêt à l'étape « {step} ». Corriger puis relancer avec --from {step}")
    print(f"\nTerminé en {(time.time() - t_all) / 60:.0f} min.\n  Notebook exécuté : {html_dir / 'projet_complet.html'}"
          f"\n  Rapport : {ROOT / 'report' / 'rapport.pdf'}")


if __name__ == "__main__":
    main()
