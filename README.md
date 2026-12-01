# Reconstruire des données corrompues avec des modèles génératifs

Projet final du cours *Introduction to Generative AI* (ESILV A4, track 1), par Richard Kuete, Clément Samson et
Oussama Khadraoui. Rendu le jeudi 3 décembre à 19h sur DVL : rapport PDF, notebook exécuté en HTML et fichiers `.py`.

L'idée est de reconstruire des données trouées avec un VAE, un GAN et un modèle de diffusion, de comparer le résultat à
des méthodes simples, puis de regarder combien de performance on récupère sur une tâche réelle. On travaille sur deux
jeux de données : des spectres de puissance cosmologiques (Quijote, environ 75 % de valeurs manquantes) et des images de
cellules sanguines (BloodMNIST, environ 50 % de pixels manquants).

La contrainte qui structure tout le code : les modèles de reconstruction n'ont le droit de voir que les données
corrompues. Les fichiers propres ne sont chargés que par les fonctions `load_*_clean_for_eval()`, et ces fonctions ne sont
appelées que dans `src/evaluate.py`.

## Lancer le projet

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128    # version CUDA de torch
python scripts/run_all.py
```

Il faut d'abord placer dans `data/` les quatre fichiers du SharePoint : `quijote_pk_corrupted.npz`,
`quijote_pk_clean.npz`, `bloodmnist_64_corrupted_b23-27c.npz` et `bloodmnist_64.npz`.

`run_all.py` exécute le notebook `notebooks/projet_complet.ipynb`, l'exporte en HTML dans `results/notebooks_html/`, puis
compile le rapport (`report/rapport.pdf`). La première exécution est longue : chez nous, sur une RTX 4050 portable,
elle a pris plus de 5 h, dont 5 h 26 rien que pour la diffusion sur les images, parce que le GPU était bridé en
puissance. En mode performance, il faut plutôt compter autour de 3 h. Les reconstructions sont sauvegardées : une deuxième exécution les
réutilise et ne prend plus qu'une vingtaine de minutes. Pour tout ré-entraîner, il suffit de passer `RETRAIN = True` au
début du notebook. Si seul le rapport doit être refait : `python scripts/run_all.py --from report`.

Un conseil pratique : brancher le portable et le mettre en profil « Performance ». En mode équilibré, on a mesuré le GPU
bridé à 27 W, ce qui rendait l'entraînement deux à trois fois plus lent.

## Organisation du code

```text
notebooks/projet_complet.ipynb   le notebook du rendu, qui fait tout de bout en bout
src/
  config.py          chemins, graine, hyperparamètres imposés des modèles aval
  utils.py           graine, choix du device, sauvegarde JSON
  data_quijote.py    chargement, split 1600/200/200, les deux normalisations
  data_blood.py      chargement des splits officiels
  downstream.py      MLP et CNN imposés, entraînement, cache des modèles
  baselines.py       moyenne, KNN, interpolation ; moyenne, inpainting Telea et Navier-Stokes
  recon_io.py        format commun des reconstructions et vérification de l'assemblage
  metrics.py         R², accuracy, macro-F1, fraction récupérée, erreurs sur les valeurs manquantes
  evaluate.py        configurations A à E
  plots.py           grille d'images
  generative/
    common.py        pertes masquées, masques d'auto-supervision, sonde de validation, EMA
    nets.py          MLP, U-Net 2D, ResNet 1D dilaté, encodeur et décodeur convolutifs
    base.py          boucle d'entraînement et early stopping
    vae.py           VAE (Richard)
    gain.py          GAIN (Clément)
    diffusion.py     diffusion conditionnelle (Oussama)
    train.py         budgets d'entraînement, entraînement, rechargement d'un modèle
scripts/
  run_all.py         notebook vers HTML, puis rapport
  build_report.py    tableaux LaTeX et chiffres clés tirés des résultats, compilation du PDF
report/rapport.tex
docs/                justification des modèles et préparation de l'oral
```

Toutes les méthodes écrivent leur reconstruction au même format : `results/recon/quijote/<méthode>.npz` contient un
tableau `Pk` de taille (2000, 500) en unités physiques, et `results/recon/blood64/<méthode>.npz` contient les trois
splits d'images en uint8. Avant d'écrire, `save_*_recon` remet les valeurs observées d'origine à leur place et vérifie
qu'elles n'ont pas bougé. L'évaluation n'a donc pas besoin de savoir quelle méthode a produit le fichier.

## Qui a fait quoi

| | Richard Kuete | Clément Samson | Oussama Khadraoui |
|---|---|---|---|
| Thème | socle commun, Quijote, VAE | BloodMNIST, baselines images, GAN | diffusion, infrastructure d'entraînement |
| Code | `config.py`, `utils.py`, `data_quijote.py`, `downstream.py`, `evaluate.py`, `metrics.py`, `recon_io.py`, baselines P(k) de `baselines.py`, `generative/vae.py` | `data_blood.py`, baselines images de `baselines.py`, `generative/gain.py`, `plots.py` | `generative/diffusion.py`, `nets.py`, `common.py`, `base.py`, `train.py` |
| Notebook | exploration de Quijote, table A/B/C, VAE (espace latent, échantillons) | exploration des images, baselines, GAIN, évaluation des images | diffusion (débruitage, incertitude), évaluation de Quijote, synthèse |
| Rapport | protocole, tableau de référence, VAE, question 1 | baselines, GAN, questions 2 et 5 | diffusion, questions 3 et 4, conclusion |
| Oral | introduction, règle sur les données propres, tableau A/B/C, idée commune | résultats sur les images, risques | résultats sur P(k), fraction récupérée, conclusion |

L'analyse des résultats, la relecture du rapport et la préparation de la présentation ont été faites ensemble.

## Quelques choix qui méritent une explication

Le MLP aval standardise ses entrées avec les statistiques du train **propre**, parce que le sujet l'impose. On considère
que ça fait partie du modèle aval, pas de la reconstruction. Les méthodes de reconstruction utilisent leurs propres
statistiques, calculées sur le train corrompu en ignorant les NaN.

Comme on n'a pas le droit de regarder les données propres, il fallait une autre façon de régler les hyperparamètres.
On cache une partie des valeurs observées du split de validation et on mesure l'erreur de reconstruction sur ces valeurs
dont on connaît la vraie valeur. Ça sert à choisir le k du KNN et à faire l'early stopping des modèles génératifs.

La fraction de performance récupérée, (score − B) / (A − B), n'a de sens que si la corruption coûte vraiment quelque
chose. Quand A − B est inférieur à 0,02, on la remplace par NaN.

Enfin, le modèle aval entraîné sur les données propres sert à trois configurations (A, B et D). Il n'est entraîné
qu'une fois puis mis en cache.
