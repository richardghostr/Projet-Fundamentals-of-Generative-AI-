# Préparer l'oral

L'oral dure 15 minutes : 5 de présentation, 5 de questions sur la présentation, puis 5 de questions individuelles sur la
partie de chacun. Pour cette dernière partie, il faut savoir réécrire la perte de son modèle et expliquer son fichier
ligne par ligne. Le plus efficace : relire `strategie_generative.md`, puis sa section ci-dessous, puis son code.

Les réponses sont formulées comme on les dirait à l'oral. Elles ne sont pas à réciter, mais à comprendre.

## Richard : socle commun, Quijote, VAE

Fichiers à maîtriser : `src/config.py`, `src/data_quijote.py`, `src/downstream.py`, `src/evaluate.py`,
`src/metrics.py`, `src/recon_io.py`, la partie Quijote de `src/baselines.py`, et `src/generative/vae.py`.

**Pourquoi deux normalisations pour P(k) ?**
Celle du MLP est imposée par le sujet : elle utilise les statistiques du train propre. Pour moi, elle fait partie du
modèle aval. Les méthodes de reconstruction, elles, n'ont pas le droit de voir le propre, donc elles utilisent des
moyennes et écarts-types calculés sur le train corrompu, en ignorant les NaN.

**Comment être sûr qu'il n'y a pas de fuite ?**
Les fichiers propres ne sont chargés que par `load_*_clean_for_eval`, et ces fonctions ne sont appelées que dans
`evaluate.py`. Toutes les reconstructions passent par `save_*_recon`, qui vérifie que les valeurs observées n'ont pas
bougé. Et les hyperparamètres sont choisis en cachant des valeurs observées du val, jamais avec le propre.

**Pourquoi la baseline moyenne donne-t-elle presque le même score que B ?**
Parce que le MLP met déjà les bins manquants à 0 après standardisation, ce qui revient à remplacer par la moyenne du
bin. Imputer la moyenne ne lui apporte donc rien de nouveau.

**Que se passe-t-il pour la fraction récupérée si A et B sont presque égaux ?**
On divise par presque zéro et le ratio n'a plus de sens. Dans ce cas, on renvoie NaN (seuil de 0,02) et on le signale.

**Écrivez la perte du VAE.**
C'est l'ELBO, mais la reconstruction ne porte que sur les valeurs observées :
Σ_j m_j (x_j − f(z)_j)² / 2σ², plus β fois le KL entre N(μ, σ²) et N(0, I), qui vaut ½ Σ (σ² + μ² − 1 − log σ²).

**Pourquoi a-t-on le droit d'ignorer les manquants dans la perte ?**
La corruption est MCAR, donc le mécanisme est ignorable. Avec un décodeur factorisé, la vraisemblance des valeurs
observées est juste le produit sur les positions observées. Ce n'est pas une approximation.

**Pourquoi donner le masque à l'encodeur ?**
Sinon, un zéro qui vient d'une valeur manquante ressemble exactement à une vraie valeur égale à la moyenne.

**Pourquoi cacher en plus des valeurs qu'on observe ?**
Pour forcer le modèle à prédire ce qu'il ne voit pas, ce qui est le vrai travail d'imputation, au lieu de recopier son
entrée. Et ça nous donne une erreur mesurable sans données propres, qu'on utilise pour l'early stopping.

**Pourquoi un latent de dimension 16 seulement pour P(k) ?**
Les spectres sont entièrement déterminés par 5 paramètres, donc ils vivent sur une variété de dimension environ 5.
16, c'est déjà large.

**Pourquoi les reconstructions du VAE sont-elles floues ?**
On décode la moyenne du postérieur. C'est une moyenne conditionnelle : elle minimise l'erreur quadratique mais gomme
les détails, comme la régression dans l'exemple du CVAE en L3.

## Clément : BloodMNIST, baselines images, GAN

Fichiers à maîtriser : `src/data_blood.py`, la partie images de `src/baselines.py`, `src/generative/gain.py`,
`src/plots.py`, et la classe `UNet2d` de `src/generative/nets.py` (utilisée par G et D).

**Comment marche l'inpainting de Telea ?**
On remplit le trou de l'extérieur vers l'intérieur (*fast marching*). Chaque nouveau pixel est une moyenne pondérée des
voisins déjà connus, selon la distance et la direction du gradient. Navier-Stokes, lui, prolonge les lignes de niveau de
l'image en résolvant une équation de fluide. Dans les deux cas, c'est local : sur un grand bloc, on n'obtient qu'une
tache floue.

**Pourquoi la baseline moyenne a-t-elle un cas particulier ?**
Le centre de l'image est presque toujours dans le bloc, donc on n'a quasiment aucune observation à cet endroit pour
calculer une moyenne. Sous 30 observations, on prend la moyenne globale du canal.

**Écrivez les pertes de GAIN.**
Pour le discriminateur, une entropie croisée entre D(x̂, h) et le masque. Pour le générateur, le terme adversarial
−E[(1 − m) log D(x̂, h)] plus α fois l'erreur quadratique sur les valeurs observées. Les termes sont calculés là où le
hint ne révèle rien (b = 0).

**À quoi sert le hint ?**
Sans lui, le discriminateur ne sait pas sur quelles valeurs se concentrer, et le jeu a une infinité de solutions. En
lui révélant 90 % du masque, Yoon et al. montrent que l'optimum devient unique : les imputations suivent
p(x manquant | x observé).

**Pourquoi pas AmbientGAN ?**
Il compare des exemples corrompus entre eux. Comme le centre de nos images est toujours masqué, la distribution à cet
endroit ne serait pas identifiable.

**Pourquoi un discriminateur par pixel ?**
GAIN ne demande pas « cette image est-elle réelle ? » mais « ce pixel est-il observé ou imputé ? ». Un U-Net entièrement
convolutif donne directement une réponse pour chacun des 64×64 pixels.

**Rôle de α ?**
Le terme de reconstruction ancre le générateur sur ce qu'on connaît et stabilise l'entraînement. L'adversarial seul est
instable, c'est le problème classique des GAN vu en L3.

**Quels sont les risques des reconstructions ? (question 5)**
Une cellule plausible mais de la mauvaise classe au centre de l'image, un biais vers une cellule « moyenne », un modèle
aval qui ne sait pas que ses entrées sont reconstruites, et dans un contexte médical, une morphologie inventée ou effacée.

## Oussama : diffusion, infrastructure d'entraînement

Fichiers à maîtriser : `src/generative/diffusion.py`, `src/generative/nets.py` (surtout `DilatedResNet1d` et `UNet2d`
avec `time=True`), `src/generative/common.py` (masques cibles, sonde, EMA), `src/generative/base.py` (boucle
d'entraînement et early stopping) et `src/generative/train.py` (budgets, entraînement, rechargement).

**Pourquoi la diffusion classique ne marche-t-elle pas ici ?**
La perte DDPM bruite un x₀ complet pour apprendre à le débruiter. Nous n'avons aucun exemple complet.

**Quelle est votre solution ?**
On s'inspire de CSDI. On cache une partie des valeurs observées, on ne bruite que ce qui n'est pas dans le contexte, on
donne le contexte au réseau, et on ne compte l'erreur que sur les valeurs cachées, dont on connaît la vérité. On apprend
ainsi la diffusion conditionnelle p(x cible | x contexte).

**Comment se passe le processus direct ?**
q(x_t | x₀) = N(√ᾱ_t x₀, (1 − ᾱ_t) I), avec ᾱ_t le produit des (1 − β_s). β est linéaire, de 1e-4 à 0,02 sur 1000 pas
pour les images, et jusqu'à 0,05 sur 200 pas pour P(k).

**Pourquoi le réseau prédit-il x₀ et pas le bruit ε comme dans DDPM ?**
On a commencé avec ε. Sur P(k), ça convergeait mal : erreur de sonde de 0,25 après 150 epochs, contre 0,05 en
prédisant x₀. Les deux sont équivalents à une pondération près, puisqu'on passe de l'un à l'autre par
ε = (x_t − √ᾱ_t x₀)/√(1 − ᾱ_t). On a donc gardé x₀.

**Comment le réseau connaît-il le pas t ?**
Par un embedding sinusoïdal, la même idée que le positional encoding, passé dans un petit MLP puis ajouté dans chaque
bloc résiduel.

**Pourquoi DDIM ?**
DDPM demande T passages séquentiels du réseau, soit 1000 pour les images. DDIM permet de sauter des pas : on en fait 50.

**Pourquoi plusieurs échantillons ?**
Chaque échantillon est une reconstruction plausible différente. Leur médiane ou leur moyenne donne une estimation, et
leur écart-type montre où le modèle hésite : surtout au centre des images.

**Pourquoi pas RePaint ?**
C'est la section 2.5 du cours. L'approximation suppose une contrainte qui varie doucement et des petits pas, alors que
l'inpainting impose une contrainte dure (diapo 64). Apprendre directement le conditionnel évite ce problème.

**Pourquoi un ResNet 1D dilaté pour P(k) ?**
Les bins sont ordonnés en k. Avec des dilatations de 1 à 64, répétées deux fois, chaque bin « voit » tout le spectre,
tout en gardant la régularité locale. Un canal supplémentaire donne log k au réseau.

**Quels paramètres cosmologiques peut-on retrouver ? (question 4)**
σ8 règle l'amplitude et se voit partout. Ωm déplace le maximum et change la pente. n_s change la pente. h est en partie
dégénéré avec Ωm. Ωb ne laisse que de petites oscillations BAO, entre k ≈ 0,05 et 0,3, que les méthodes lissantes
effacent.

**La reconstruction est-elle plus utile pour P(k) ou pour les images ? (question 3)**
P(k) est très redondant : avec une centaine de bins, le spectre est presque déterminé, donc l'information perdue se
retrouve. Sur les images, le bloc efface la cellule elle-même : l'information n'existe plus nulle part.

## Les 5 minutes de présentation

Une proposition de découpage :

1. **Richard (1 min 40)** : le problème, la règle sur les données propres, les deux jeux de données, le tableau A/B/C,
   et l'idée commune (perte masquée et auto-supervision).
2. **Clément (1 min 40)** : les images, la grille de reconstructions, les résultats D/E, les risques.
3. **Oussama (1 min 40)** : P(k), l'erreur en fonction de k, les R² par paramètre, la fraction récupérée et la conclusion.

## Les chiffres à avoir en tête

| | Quijote ($R^2$ moyen) | BloodMNIST (accuracy) |
|---|---|---|
| A (propre) | 0,79 | 0,95 |
| B (corrompu, rien fait) | −0,93 | 0,04 |
| C (ré-entraîné sur corrompu) | 0,35 | 0,85 |
| D avec la diffusion | 0,62 (ρ = 0,90) | 0,795 (ρ = 0,83) |
| E avec la diffusion | 0,63 | 0,90 |

Ce qu'il faut savoir raconter :

- **L'interpolation sur P(k)** a la meilleure erreur moyenne (0,004) mais un des pires R² en D (0,18). Ses erreurs se
  concentrent aux petits $k$, où elle doit extrapoler (P(k) surestimé d'un facteur 2,3 au premier bin), et c'est là que
  se lisent $\Omega_m$, $n_s$ et $h$.
- **La diffusion** est la meilleure au niveau tâche sur les deux jeux de données. Sur les images, elle est aussi la
  meilleure en erreur pixel (PSNR 21,5 dB).
- **Le VAE** a presque la même erreur pixel que la diffusion, mais fait moins bien que l'inpainting en D : trop flou.
- **GAIN** produit des stries multicolores sur les images (accuracy de 0,28 en D, pire que la moyenne). Il est correct
  sur P(k) (0,43).
- **Paramètres** : $\sigma_8$ > 0,99 partout ; $\Omega_m$ 0,94 ; $n_s$ 0,72 ; $h$ et $\Omega_b$ au mieux 0,31 et 0,16
  (déjà 0,58 et 0,51 sur propre).
- **En B**, le CNN tombe à 4 % d'accuracy, moins que le hasard (12,5 %).
