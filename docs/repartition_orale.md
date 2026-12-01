# Répartition de l'oral / Oral presentation plan

*Version française d'abord, English version below.*

---

## Version française

L'oral dure 15 minutes : 5 minutes de présentation, 5 minutes de questions sur la présentation, puis 5 minutes de
questions individuelles sur la partie de chacun. Pour la présentation, on se partage le temps en trois blocs d'environ
1 min 40, dans l'ordre logique du projet : le problème et le protocole, puis les images, puis P(k) et la conclusion.

### Richard Kuete (≈ 1 min 40) : le problème, le protocole, l'idée commune

**Figures à montrer :** `blood_examples.png` (une image propre, corrompue et son masque), le tableau A/B/C
(`reference_bars.png`).

**Ce qu'il dit :**
- Le problème : deux jeux de données troués, des spectres cosmologiques (75 % de bins manquants) et des images de
  cellules sanguines (50 % de pixels manquants, avec un bloc au centre). On veut les reconstruire avec un VAE, un GAN et
  une diffusion, et voir si ça aide une vraie tâche.
- La contrainte : les modèles de reconstruction ne voient jamais les données propres. Elles ne servent qu'à évaluer.
- Ce que coûte la corruption si on ne fait rien (B) : le R² moyen passe de 0,79 à −0,93, et l'accuracy de 0,95 à 0,04,
  moins que le hasard. Ré-entraîner sur les données trouées (C) remonte à 0,35 et 0,85.
- L'idée commune aux trois modèles : comme la corruption est aléatoire (MCAR), on n'apprend que sur les valeurs
  observées, et on en cache une partie pour apprendre à les reconstruire. C'est aussi ce qui permet de régler les
  modèles sans données propres.

**Transition :** « Clément va vous montrer ce que ça donne sur les images. »

### Clément Samson (≈ 1 min 40) : les images et les risques

**Figures à montrer :** `blood_zoom_center.png` (zoom sur le centre), `blood_f1_per_class_D.png` ou le tableau
BloodMNIST.

**Ce qu'il dit :**
- Le point clé : le centre de l'image, là où est la cellule, n'est observé que dans 4,5 % des cas. Aucun modèle ne peut
  y apprendre directement.
- Sur le zoom : Telea et Navier-Stokes prolongent les bords et font parfois disparaître la cellule ; le VAE et la
  diffusion en dessinent une ; GAIN produit des stries multicolores.
- Les chiffres : la diffusion est la meilleure, en erreur pixel (PSNR 21,5 dB) comme pour la tâche (0,795 d'accuracy
  en D, 0,90 en E). Le VAE a presque la même erreur, mais il est trop flou pour le CNN. GAIN échoue (0,28).
- Les risques : la cellule dessinée au centre est une invention, même quand elle est juste. L'écart-type de la diffusion
  montre que le contour et le noyau restent incertains, alors que l'image paraît nette.

**Transition :** « Oussama va parler des spectres, où le résultat est plus surprenant. »

### Oussama Khadraoui (≈ 1 min 40) : P(k), la fraction récupérée, la conclusion

**Figures à montrer :** `quijote_mae_vs_k.png` (erreur et biais en fonction de k), `recovered_fraction.png`.

**Ce qu'il dit :**
- Le paradoxe de l'interpolation : c'est la meilleure méthode en erreur moyenne (0,004), mais l'une des pires pour la
  tâche (R² de 0,18). Aux petits k, elle doit extrapoler, et surestime P(k) d'un facteur 2,3 au premier bin. Or c'est là
  que se lisent Ωm, n_s et h.
- La diffusion est la plus précise aux petits k et obtient le meilleur R² (0,62, soit 90 % de la perte récupérée).
- Les paramètres : σ8 est retrouvé partout (R² > 0,99), Ωm bien (0,94), n_s en partie (0,72), h et Ωb restent hors
  d'atteinte, déjà difficiles sur données propres.
- Conclusion : la diffusion conditionnelle est la seule méthode qui améliore nettement les deux tâches, et une
  reconstruction ne se juge pas seulement à son erreur moyenne, mais à l'endroit où se trouvent ses erreurs.

### Questions

- **5 minutes sur la présentation** : celui dont la partie est concernée répond en premier, les autres complètent.
- **5 minutes individuelles** : chacun révise sa section de `docs/preparation_oral.md`, et doit savoir réécrire la perte
  de son modèle (ELBO masqué pour Richard, pertes de GAIN pour Clément, perte de diffusion pour Oussama).

### À préparer avant l'oral

- Faire une répétition chronométrée : 5 minutes, pas plus.
- Vérifier que les figures sont lisibles à l'écran (agrandir les légendes si besoin).
- Garder le tableau des chiffres clés de `docs/preparation_oral.md` sous les yeux.

---

## English version

The oral exam lasts 15 minutes: a 5-minute presentation, 5 minutes of questions on the presentation, then 5 minutes of
individual questions on each person's part. For the presentation, we split the time into three blocks of about
1 min 40 s, following the logical order of the project: the problem and protocol, then the images, then P(k) and the
conclusion.

### Richard Kuete (≈ 1 min 40 s): the problem, the protocol, the shared idea

**Figures to show:** `blood_examples.png` (a clean image, its corrupted version and the mask), the A/B/C results
(`reference_bars.png`).

**What he says:**
- The problem: two datasets with holes, cosmological power spectra (75% of bins missing) and blood cell images (50% of
  pixels missing, including a block in the centre). We reconstruct them with a VAE, a GAN and a diffusion model, and check
  whether it helps a real task.
- The constraint: reconstruction models never see the clean data. Clean data is only used for evaluation.
- What corruption costs if we do nothing (B): the mean R² drops from 0.79 to −0.93, and accuracy from 0.95 to 0.04,
  below chance. Retraining on corrupted data (C) brings it back to 0.35 and 0.85.
- The idea shared by the three models: since the corruption is random (MCAR), we only learn from observed values, and we
  hide some of them on purpose so the model learns to reconstruct them. This is also how we tune the models without
  clean data.

**Transition:** "Clément will show you what this gives on the images."

### Clément Samson (≈ 1 min 40 s): images and risks

**Figures to show:** `blood_zoom_center.png` (zoom on the centre), `blood_f1_per_class_D.png` or the BloodMNIST table.

**What he says:**
- The key point: the centre of the image, where the cell is, is observed in only 4.5% of images. No model can learn it
  directly.
- On the zoom: Telea and Navier-Stokes extend the edges and sometimes make the cell disappear; the VAE and the diffusion
  model draw one; GAIN produces multicoloured stripes.
- The numbers: diffusion is the best, both in pixel error (PSNR 21.5 dB) and on the task (0.795 accuracy in D, 0.90
  in E). The VAE has almost the same error but is too blurry for the CNN. GAIN fails (0.28).
- The risks: the cell drawn in the centre is invented, even when it happens to be right. The standard deviation of the
  diffusion samples shows that the contour and nucleus remain uncertain, even though the image looks sharp.

**Transition:** "Oussama will talk about the spectra, where the result is more surprising."

### Oussama Khadraoui (≈ 1 min 40 s): P(k), recovered fraction, conclusion

**Figures to show:** `quijote_mae_vs_k.png` (error and bias as a function of k), `recovered_fraction.png`.

**What he says:**
- The interpolation paradox: it is the best method in mean error (0.004), but one of the worst for the task (R² of
  0.18). At small k it has to extrapolate, and overestimates P(k) by a factor of 2.3 at the first bin. That is exactly
  where Ωm, n_s and h are encoded.
- Diffusion is the most accurate at small k and gets the best R² (0.62, i.e. 90% of the loss recovered).
- Parameters: σ8 is recovered everywhere (R² > 0.99), Ωm well (0.94), n_s partly (0.72), while h and Ωb stay out of
  reach, as they are already hard on clean data.
- Conclusion: conditional diffusion is the only method that clearly improves both tasks, and a reconstruction should not
  be judged only by its mean error, but by where its errors are.

### Questions

- **5 minutes on the presentation:** whoever covered the topic answers first, the others add to it.
- **5 individual minutes:** each person reviews their section of `docs/preparation_oral.md` and should be able to write
  down their model's loss (masked ELBO for Richard, GAIN losses for Clément, diffusion loss for Oussama).

### Before the oral

- Do a timed rehearsal: 5 minutes, no more.
- Check that the figures are readable on screen (enlarge legends if needed).
- Keep the key-numbers table from `docs/preparation_oral.md` at hand.
