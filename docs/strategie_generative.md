# Entraîner un VAE, un GAN et une diffusion sans jamais voir une donnée propre

Ce document explique comment on a adapté les trois modèles du cours au fait que tous nos exemples d'entraînement sont
troués. Il sert de base à la partie « méthodes » du rapport et aux questions de l'oral. Le code commun aux trois
modèles se trouve dans `src/generative/common.py`.

## Le cadre commun

On note $x \in \mathbb{R}^d$ un exemple ($d=500$ pour un spectre, $d=3\times64\times64$ pour une image) et
$m \in \{0,1\}^d$ son masque d'observation, avec $m_j=1$ quand la valeur est observée. Attention, le fichier de données
utilise la convention inverse (`True` = manquant). Dans le code, on travaille donc avec `obs = ~mask`.

Le point de départ est la façon dont les données ont été abîmées. Les positions manquantes sont tirées au hasard, sans
lien avec les valeurs elles-mêmes : c'est le cas MCAR. Dans ce cas, le mécanisme de perte est *ignorable*, et on peut
apprendre $p_\theta(x)$ en maximisant simplement la vraisemblance de ce qu'on observe :

$$\log p_\theta(x_o) = \log \int p_\theta(x_o, x_{\bar o})\, dx_{\bar o}.$$

Pas besoin de modéliser le masque. Les trois modèles reposent sur cette idée, qu'on décline en quatre principes.

**Retirer les manquants de la perte.** Si le décodeur est factorisé sachant le latent,
$p(x\mid z) = \prod_j \mathcal N(x_j; f_j(z), \sigma^2)$, alors la vraisemblance des observations ne garde que les
termes où $m_j=1$. En pratique, cela donne `masked_mse(pred, x, obs)`. Ce n'est pas un bricolage : c'est exactement la
vraisemblance des données observées.

**Cacher une partie de ce qu'on voit.** Si on se contente du premier principe, le modèle peut apprendre à recopier son
entrée sans jamais apprendre à combler un trou. On masque donc à chaque pas une partie des valeurs observées
(`quijote_target_mask`, `blood_target_mask`). Le modèle doit les prédire sans les voir, et comme on connaît leur vraie
valeur, on peut le corriger. Il apprend ainsi $p(x_{\text{cible}} \mid x_{\text{contexte}})$, ce qui est précisément la
tâche d'imputation.

**Régler sans tricher.** Le même mécanisme sert à choisir les hyperparamètres. On cache des valeurs observées du split
de validation et on mesure l'erreur sur ces valeurs. C'est ce qui décide du k du KNN (`select_by_self_masking`) et de
l'early stopping des trois modèles (`fixed_probe`). Les données propres n'interviennent qu'à la toute fin, dans les
tableaux de résultats.

**Ne jamais toucher aux valeurs observées.** La reconstruction finale est $\hat x = m\odot x + (1-m)\odot \tilde x$ ;
`save_*_recon` le vérifie avant d'écrire le fichier.

Pour la normalisation, on prend $\log_{10}P(k)$ standardisé par bin avec les moyennes et écarts-types du train corrompu
(calculés en ignorant les NaN, classe `CorruptedScaler`). Pour les images, on travaille dans $[0,1]$ pour le VAE et GAIN,
et dans $[-1,1]$ pour la diffusion, comme c'est l'usage. Le MLP aval, lui, garde la normalisation imposée par le sujet
(statistiques du train propre). On la considère comme une partie du modèle aval, pas de la reconstruction.

### Le problème du centre des images

En regardant les masques de BloodMNIST, on s'est rendu compte que le bloc fait environ 32 pixels de côté et que son
centre n'est décalé que de ±16 pixels au maximum. Le pixel central de l'image n'est donc presque jamais observé, et c'est
justement là que se trouve la cellule. Aucun modèle ne peut y être supervisé directement. Ce qu'il y dessine vient de ce
qu'il a appris ailleurs, transféré par l'équivariance par translation des convolutions. Cela a trois conséquences dans
le code et dans l'analyse :

- les blocs cibles de l'auto-supervision sont placés n'importe où dans l'image (`random_block_mask`), pour que le modèle
  apprenne à combler des blocs là où on connaît la vérité ;
- on utilise des réseaux entièrement convolutifs ;
- c'est l'endroit où le risque de valeurs « plausibles mais fausses » est le plus fort, ce qui alimente la question 5.

## VAE : ELBO masqué (Richard)

On reprend l'ELBO du cours L3, mais en ne reconstruisant que les valeurs observées :

$$\mathcal L(x_o) = \mathbb E_{q_\phi(z\mid \tilde x, \tilde m)}\Big[-\tfrac{1}{2\sigma^2}\textstyle\sum_j m_j\,(x_j - f_\theta(z)_j)^2\Big] - \beta\, D_{KL}\big(q_\phi(z\mid\tilde x,\tilde m)\,\|\,\mathcal N(0,I)\big) \;\le\; \log p_\theta(x_o)$$

L'encodeur reçoit à la fois les valeurs et le masque, $[\tilde x \odot \tilde m,\ \tilde m]$. Sans le masque, un 0 dû à
une valeur manquante serait indiscernable d'une vraie valeur nulle (qui vaut en plus la moyenne en espace standardisé).
$\tilde m$ est le masque de contexte, donc une partie seulement de $m$, mais la perte porte sur toutes les valeurs
observées. Le VAE se comporte ainsi comme un autoencodeur débruitant (DLB §14.2.2, vu en L3).

L'échantillonnage passe par la reparamétrisation $z = \mu + \sigma\odot\epsilon$ (L1 diapo 17, L3 diapo 20), et le KL
s'écrit en forme fermée. Pour imputer, on décode simplement la moyenne $\mu$ du postérieur, puis on remet les valeurs
observées à leur place.

Côté architecture, on utilise pour P(k) un MLP $1000 \to 512 \to 256 \to (\mu,\log\sigma^2)$ avec un latent de dimension
16, et un décodeur symétrique. On n'a pas besoin de plus : les spectres sont entièrement déterminés par 5 paramètres, donc
ils vivent sur une variété de dimension environ 5 (l'hypothèse de variété du cours L1). Pour les images, on utilise un
encodeur convolutif (4 canaux en entrée, de 64 à 4 pixels, 32/64/128/256 canaux) avec un latent de 128, et un décodeur
en convolutions transposées (L1 diapo 52). Réglages : $\beta=1$, $\sigma=0{,}1$, Adam à $10^{-3}$.

On s'attend à des reconstructions plutôt lisses, voire floues : on décode une moyenne, ce qui est bon pour la MSE mais
pauvre en textures dans le bloc central (c'est le phénomène de la diapo CVAE en L3).

## GAN : GAIN (Clément)

On a d'abord pensé à AmbientGAN, où le discriminateur compare de faux exemples corrompus à de vrais exemples corrompus.
Le problème, c'est que le centre des images n'est jamais observé : la distribution à cet endroit ne serait pas
identifiable. On a donc retenu GAIN (Yoon et al., 2018), conçu exactement pour l'imputation.

Le générateur reçoit les valeurs connues et du bruit à la place des manquantes,
$\bar x = G(m\odot x + (1-m)\odot\eta,\ m)$ avec $\eta \sim \mathcal N(0, 0{,}1^2)$, puis on assemble
$\hat x = m\odot x + (1-m)\odot\bar x$. Le discriminateur ne juge pas l'exemple entier : il donne pour chaque valeur la
probabilité qu'elle soit réelle. Pour que le jeu ait un optimum unique, on lui donne un indice (le *hint*)
$h = b\odot m + \tfrac12(1-b)$ avec $b\sim\text{Bernoulli}(0{,}9)$ ; c'est le résultat central de l'article. Les pertes
sont calculées sur les positions où $b=0$ :

$$\mathcal L_D = -\mathbb E\big[m^\top\log D + (1-m)^\top\log(1-D)\big],\qquad
\mathcal L_G = -\mathbb E\big[(1-m)^\top \log D\big] + \alpha\,\frac{\|m\odot(x-\bar x)\|^2}{\|m\|_1}.$$

Le terme adversarial pousse le générateur à produire des valeurs indiscernables des vraies. Le terme de reconstruction
($\alpha=100$) l'ancre sur les valeurs connues et stabilise l'entraînement. À l'optimum, les imputations suivent
$p(x_{\bar o}\mid x_o)$.

Pour les images, G et D sont des U-Net entièrement convolutifs, et D rend une carte de probabilités de taille 64×64.
On ajoute la même auto-supervision par blocs placés n'importe où, et une augmentation par rotations de 90° et symétries
(une cellule n'a pas d'orientation), appliquée en même temps à l'image et au masque. Les deux réseaux utilisent Adam
($2\cdot10^{-4}$, $\beta_1=0{,}5$) et la précision mixte sur GPU. Pour P(k), G et D sont de simples MLP.

Le risque connu, ce sont les instabilités et le mode collapse (L3 diapo 31). Comme la perte d'un GAN ne dit pas grand-chose
de la qualité, on se fie à l'erreur sur la sonde de validation pour garder le meilleur epoch.

## Diffusion conditionnelle (Oussama)

La perte DDPM du cours (L4 diapo 70), $\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon, t)\|^2$,
suppose qu'on dispose d'un $x_0$ complet, ce qui n'est jamais notre cas. On s'est inspiré de CSDI (Tashiro et al., 2021) :
on ne bruite que les valeurs cachées et on conditionne le réseau sur le reste.

1. Pour chaque exemple, on tire des cibles $m^{tgt}$ parmi les valeurs observées et on garde le reste comme contexte,
   $m^{ctx} = m - m^{tgt}$. Pour P(k), chaque spectre cache une fraction tirée uniformément entre 20 % et 80 % de ses bins
   observés, ce qui couvre des contextes riches et pauvres. Pour les images, les cibles sont un bloc placé n'importe où
   et des pixels épars, comme dans la vraie corruption.
2. On bruite : $x_t = \sqrt{\bar\alpha_t}\,x + \sqrt{1-\bar\alpha_t}\,\epsilon$.
3. Le réseau reçoit $[x_t\odot(1-m^{ctx}),\ x\odot m^{ctx},\ m^{ctx}]$ et le pas $t$, et on ne compte l'erreur que sur
   les cibles.

Au départ, on a fait prédire le bruit $\epsilon$ au réseau, comme dans DDPM. Sur P(k), ça convergeait lentement (erreur
de sonde de 0,25 après 150 epochs). En faisant prédire directement $\hat x_0$, avec la perte
$\|m^{tgt}\odot(x-\hat x_0)\|^2$, on descend à 0,05 au même nombre d'epochs. Les deux formulations sont équivalentes à une
pondération près selon $t$, puisque $\hat\epsilon=(x_t-\sqrt{\bar\alpha_t}\hat x_0)/\sqrt{1-\bar\alpha_t}$. On a gardé
$\hat x_0$ pour les deux jeux de données.

Cet objectif est celui de la diffusion conditionnelle $p(x^{tgt}\mid x^{ctx})$ (L4 diapo 65). À l'inférence, le contexte
devient tout ce qui est observé, et on part d'un bruit gaussien sur les valeurs manquantes. Pour gagner du temps, on fait
50 pas DDIM plutôt que les 1000 pas de DDPM (L4 diapo 73). On utilise les poids moyennés par EMA. On tire plusieurs
échantillons : 10 pour P(k), dont on garde la médiane, et 2 pour les images, dont on garde la moyenne (faute de temps de
calcul). Leur écart-type donne une carte d'incertitude, très parlante pour la question des risques.

Pour les réseaux, le pas $t$ est encodé par un embedding sinusoïdal (L4 diapo 72) injecté dans chaque bloc. Pour P(k),
on utilise un ResNet 1D à convolutions dilatées (1 à 64, deux fois) : son champ réceptif couvre les 500 bins, et un canal
supplémentaire donne $\log k$ au réseau. Pour les images, on utilise un U-Net 2D (L4 diapo 71) à 7 canaux d'entrée,
avec 64/128/256 canaux et une attention au niveau 16×16. Le bruitage suit un $\beta$ linéaire de $10^{-4}$ à $0{,}02$ sur
$T=1000$ pas pour les images, et de $10^{-4}$ à $0{,}05$ sur $T=200$ pour P(k). Sur notre GPU portable, l'entraînement
(40 epochs) et l'imputation des images ont pris 5 h 26 au total, le GPU ayant été bridé une bonne partie du temps. Sur
P(k), la diffusion a pris 24 min.

Une autre piste aurait été d'entraîner une diffusion non conditionnelle (Ambient Diffusion), puis de faire l'inpainting
avec RePaint. C'est la section 2.5 du cours (« multiplying distributions »), avec $r(x) = \mathbb 1[x_o = y_o]$. Mais
la diapo 64 explique que cette approximation se dégrade quand la contrainte est dure, ce qui est le cas de
l'inpainting. On a préféré apprendre directement le conditionnel.

## Ce qu'on s'attendait à voir avant les résultats

| Question | Notre intuition de départ | Comment la vérifier |
|---|---|---|
| Données ou tâche ? | Les deux classements peuvent diverger : une reconstruction floue minimise la MSE, mais le CNN a besoin de textures | comparer le classement par erreur et le classement D/E |
| Génératifs ou baselines ? | Pour P(k), l'interpolation log-log devrait être dure à battre (spectres lisses, trous courts). Pour les images, le bloc central dépasse ce que Telea et NS savent faire | erreur en fonction de k ; MSE séparée bloc / pixels épars |
| Tabulaire ou images ? | À voir avec la fraction récupérée. Pour P(k), la baseline moyenne donne forcément D ≈ B, puisque le MLP remplace déjà les manquants par la moyenne | tableau final |
| Paramètres cosmologiques | σ8 (amplitude) et Ωm (position du maximum) devraient résister ; n_s (pente) un peu moins ; h est en partie dégénéré avec Ωm ; Ωb ne se voit que dans les petites oscillations BAO, que l'interpolation risque d'effacer | R² par paramètre, erreur zoomée sur la zone BAO |
| Risques | Hallucinations au centre des images, biais vers une cellule ou une cosmologie « moyenne », variance sous-estimée, fausse confiance | cartes d'incertitude, matrices de confusion |
