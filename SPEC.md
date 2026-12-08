# Projet Deep Learning — Super-résolution de visages avec SRGAN

> Fichier de contexte pour Claude Code. À placer à la racine du dépôt.
> Il décrit le projet, les contraintes de l'école, l'architecture du code et le planning.

---

## 1. Contexte

- **Cadre** : projet de deep learning en binôme (thème imposé : les réseaux adverses génératifs, GAN).
- **Application choisie** : super-résolution (×4) d'images de visages.
- **Objectif** : reconstruire un visage net en **128×128** à partir d'une version dégradée en **32×32**, et montrer qu'un GAN (SRGAN) produit des visages plus réalistes qu'un CNN classique entraîné avec une perte MSE.
- **Soutenance** : semaine 51, 15 minutes de présentation (PowerPoint) avec une **démo**. Le code et la présentation sont à déposer après la soutenance.

### Contraintes imposées par l'énoncé
1. **Comparer la méthode à au moins une méthode de référence** (par exemple le CNN vu en TP) avec des **métriques chiffrées**.
2. **L'usage d'outils d'IA générative est autorisé mais doit être signalé** dans la présentation.
3. **Chaque membre du binôme doit pouvoir expliquer l'ensemble du code.** → Le code doit rester simple, lisible et commenté.
4. **Les codes repris ou adaptés doivent être cités** (lien du dépôt d'origine), et **les modifications clairement indiquées** (voir `MODIFICATIONS.md`).
5. **Adapter les codes de référence à d'autres données que celles des références est valorisé** : les implémentations de référence utilisent DIV2K ; nous utilisons **CelebA**.
6. **Les temps d'entraînement doivent être compatibles avec les séances** : petits modèles et sous-ensembles de données pour les premiers tests.
7. La présentation doit comporter : **le problème traité, les données, le principe de la méthode, les résultats et leurs limites**.

---

## 2. Consignes pour Claude Code

- **Framework** : Python 3 + **TensorFlow 2 / Keras** (c'est celui que l'équipe maîtrise). Ne pas passer à PyTorch, sauf pour le calcul de la métrique LPIPS (package `lpips`), isolé dans le script d'évaluation.
- **Lisibilité avant tout** : code simple, fonctions courtes, **commentaires et docstrings en français**. Éviter les abstractions inutiles : chaque membre doit pouvoir expliquer chaque ligne.
- **Expliquer ce qui est fait** : quand tu écris ou modifies du code, résume en quelques phrases le principe et les choix faits, pour que l'équipe puisse le justifier à l'oral.
- **Petits modèles par défaut** : 8 blocs résiduels pour le générateur, et des sous-ensembles de données pour les tests.
- **Reproductibilité** : fixer les graines aléatoires (`numpy`, `tensorflow`, `random`) et centraliser les hyperparamètres dans `config.py`.
- **Robustesse aux coupures Colab/Kaggle** : sauvegarder des checkpoints réguliers (par exemple toutes les N époques) et permettre la reprise d'un entraînement.
- **Traçabilité** : toute reprise de code externe doit être citée en commentaire en tête de fichier (lien du dépôt) et notée dans `MODIFICATIONS.md`.
- **Environnement cible** : notebooks et scripts exécutables sur **Google Colab ou Kaggle (GPU T4)**. L'inférence et la démo doivent fonctionner **sur CPU**.

---

## 3. Données

- **Dataset** : **CelebA**, version « Align & Cropped » (environ 200 000 visages centrés et alignés, 178×218 pixels).
- **Source conseillée** : Kaggle, « CelebFaces Attributes (CelebA) Dataset » (environ 1,3 Go). Le téléchargement via `tensorflow-datasets` échoue souvent.
- **Licence** : usage réservé à la recherche non commerciale. À mentionner dans la présentation.

### Préparation des paires
1. Recadrage central : 178×218 → **178×178**.
2. Redimensionnement → **128×128** : image haute résolution (HR), la cible.
3. Réduction bicubique ×4 → **32×32** : image basse résolution (LR), l'entrée du modèle.
4. Normalisation des pixels : entrée LR dans [0, 1], sortie HR dans [-1, 1] si le générateur finit par un `tanh` (à garder cohérent partout).

### Découpage
| Phase | Train | Validation | Test |
|---|---|---|---|
| Premiers tests | ~5 000 | 500 | 500 |
| Résultats finaux | ~30 000 | 1 000 | 1 000 |

Le jeu de test est fixé une fois pour toutes et ne sert qu'à l'évaluation finale. Pipeline avec `tf.data` (cache, shuffle, batch, prefetch).

### Datasets optionnels
- **DIV2K** : pour valider le pipeline sur les données de référence, si besoin.
- **RealSR / DRealSR** (vraies paires prises à deux focales) : extension pour tester une vraie dégradation et montrer les limites du modèle.

---

## 4. Méthodes comparées

| Méthode | Rôle | Principe |
|---|---|---|
| **Bicubique** | Référence sans apprentissage | Interpolation mathématique ×4 |
| **SRCNN** | Référence CNN « type TP » | 3 couches convolutives, perte MSE ; l'entrée est l'image LR déjà agrandie en bicubique |
| **SRResNet** | Référence CNN plus forte | Le générateur de SRGAN, entraîné seul avec la MSE |
| **SRGAN** | Méthode principale | SRResNet + discriminateur + perte perceptuelle VGG |

SRResNet sert à la fois de **référence** et d'**initialisation du générateur de SRGAN** (pré-entraînement MSE, comme dans l'article).

### SRCNN (Dong et al., 2014)
- Conv 9×9, 64 filtres, ReLU → Conv 1×1 (ou 5×5), 32 filtres, ReLU → Conv 5×5, 3 filtres.
- Entrée : image LR agrandie en bicubique à 128×128. Perte : MSE.

### Générateur SRResNet (version allégée)
- Conv 9×9, 64 filtres + PReLU.
- **8 blocs résiduels** (au lieu de 16) : Conv 3×3 → BatchNorm → PReLU → Conv 3×3 → BatchNorm, plus une connexion résiduelle.
- Conv 3×3 + BatchNorm, plus une connexion résiduelle globale.
- **2 blocs de sur-échantillonnage ×2** : Conv 3×3 (256 filtres) → **pixel shuffle** (`tf.nn.depth_to_space`, facteur 2) → PReLU. Soit ×4 au total.
- Conv 9×9, 3 filtres + `tanh`.

### Discriminateur
- Suite de convolutions 3×3 avec un nombre de filtres croissant (64 → 512), des strides de 2 pour réduire la taille, BatchNorm et LeakyReLU (0,2).
- Dense(1024) + LeakyReLU → Dense(1) (logit).

### Pertes de SRGAN
- **Perte de contenu (perceptuelle)** : MSE entre les features **VGG19** (pré-entraîné ImageNet, `tf.keras.applications.VGG19`, couche `block5_conv4`) de l'image générée et de l'image HR. Attention au prétraitement VGG (`preprocess_input`) et à l'échelle des pixels.
- **Perte adverse** : entropie croisée binaire, avec un poids d'environ **1e-3**.
- **Perte totale du générateur** = perte de contenu + 1e-3 × perte adverse.

### Entraînement (ordres de grandeur, à ajuster)
- Optimiseur : Adam (lr = 1e-4, beta_1 = 0,9).
- Batch : 16 à 32.
- Étape 1 : pré-entraînement SRResNet avec la MSE.
- Étape 2 : entraînement SRGAN à partir des poids de SRResNet, en alternant mise à jour de D et mise à jour de G.
- Temps estimés sur GPU T4 : SRCNN ~30 min, SRResNet ~1-2 h, SRGAN ~2-4 h (à vérifier dès les premiers tests).

---

## 5. Évaluation

### Métriques (sur le jeu de test, pour chaque méthode)
- **PSNR** (`tf.image.psnr`) et **SSIM** (`tf.image.ssim`) : fidélité au pixel près.
- **LPIPS** (package `lpips`, PyTorch, réseau AlexNet) : distance perceptuelle. Plus c'est bas, mieux c'est.
- **Bonus** : évaluation humaine en aveugle (5 à 10 personnes choisissent l'image la plus réaliste entre SRResNet et SRGAN).

Les métriques sont calculées sur des images ramenées dans [0, 1] (ou [0, 255]) de façon identique pour toutes les méthodes.

### Résultat attendu (à discuter dans la présentation)
SRResNet aura probablement le **meilleur PSNR et SSIM** mais des visages lisses et flous. SRGAN sera **plus net et réaliste** (meilleur LPIPS), avec un PSNR un peu plus faible. C'est le **compromis perception-distorsion** (Blau & Michaeli, 2018).

### Figures à produire
- Grille comparative par visage : LR (32×32) / bicubique / SRCNN / SRResNet / SRGAN / HR original.
- Zooms sur les yeux et les cheveux.
- Courbes de perte (G et D) et évolution du PSNR en validation.
- Tableau récapitulatif des métriques.
- **Cas d'échec** : profils, lunettes, visages partiellement cachés, artefacts du GAN.

---

## 6. Démo

- Interface **Gradio** : on charge une photo (ou on choisit un exemple du jeu de test). L'image est réduite en 32×32, puis on affiche côte à côte bicubique / SRResNet / SRGAN / original.
- Fonctionne sur CPU avec les poids sauvegardés.
- Prévoir une version de secours (images pré-calculées) au cas où la démo en direct échoue.

---

## 7. Structure du dépôt proposée

```
.
├── CLAUDE.md               # Ce fichier
├── README.md               # Présentation du projet, installation, lancement
├── MODIFICATIONS.md        # Codes repris (liens) + modifications apportées
├── IA_GENERATIVE.md        # Trace de l'usage d'outils d'IA générative
├── requirements.txt
├── config.py               # Hyperparamètres, chemins, graines
├── data/                   # (ignoré par git) CelebA brut et prétraité
├── src/
│   ├── data.py             # Chargement CelebA, création des paires LR/HR, tf.data
│   ├── models/
│   │   ├── srcnn.py
│   │   ├── srresnet.py     # Générateur (sert aussi pour SRGAN)
│   │   └── discriminator.py
│   ├── losses.py           # MSE, perte perceptuelle VGG, perte adverse
│   ├── train_srcnn.py
│   ├── train_srresnet.py
│   ├── train_srgan.py
│   ├── evaluate.py         # PSNR, SSIM, LPIPS sur le jeu de test → tableau CSV
│   └── visualize.py        # Grilles comparatives, zooms, courbes
├── notebooks/
│   └── colab_kaggle.ipynb  # Notebook d'exécution sur GPU
├── checkpoints/            # (ignoré par git) poids sauvegardés
├── results/                # Figures et tableaux pour la présentation
└── demo/
    └── app.py              # Interface Gradio
```

---

## 8. Planning

### Semaine 47 : cadrage
- [ ] Déclarer le sujet dans le tableau Excel de l'école.
- [ ] Lire l'article SRGAN (introduction, méthode, résultats).
- [ ] Créer l'environnement Colab / Kaggle et télécharger CelebA.
- [ ] Répartir les tâches.

### Semaine 48 : données et références
- [ ] `src/data.py` : pipeline CelebA → paires LR/HR.
- [ ] Bicubique + métriques : c'est le plancher à battre.
- [ ] SRCNN : implémentation et entraînement sur 5 000 images.
- [ ] Générateur SRResNet : implémentation et test sur un petit sous-ensemble.

### Entre S48 et S50 (en dehors des séances)
- [ ] Pré-entraînement SRResNet (MSE) sur 30 000 images.
- [ ] Discriminateur + perte VGG.
- [ ] Entraînement SRGAN à partir des poids de SRResNet, avec checkpoints réguliers.

### Semaine 50 : résultats et préparation
- [ ] `evaluate.py` : tableau comparatif sur le jeu de test.
- [ ] Figures comparatives, zooms, cas d'échec.
- [ ] Démo Gradio + version de secours.
- [ ] Plan de la présentation.

### Semaine 51 : soutenance
- [ ] Présentation de 15 min avec démo.
- [ ] Dépôt de la présentation et du code.

---

## 9. Répartition en binôme

| Membre 1 | Membre 2 |
|---|---|
| Pipeline de données (CelebA → paires) | Bicubique + SRCNN |
| Générateur SRResNet + pré-entraînement | Discriminateur + perte VGG |
| Entraînement SRGAN | Script d'évaluation (PSNR, SSIM, LPIPS) |
| Démo Gradio | Figures et tableaux de résultats |

**Ensemble** : relecture croisée du code (chacun doit pouvoir tout expliquer) et présentation.

---

## 10. Structure de la présentation (15 min)

1. **Le problème** (1 min 30) : pourquoi la super-résolution de visages (restauration de vieilles photos, visioconférence en basse qualité, vidéosurveillance).
2. **Les données** (1 min 30) : CelebA, préparation, fabrication des paires.
3. **La méthode** (4 min) : principe d'un GAN, architecture de SRGAN, perte perceptuelle, différence avec un CNN entraîné avec la MSE.
4. **Les résultats** (4 min) : tableau de métriques, comparaisons visuelles.
5. **La démo** (2 min).
6. **Les limites** (1 min 30) :
   - le GAN **invente** des détails plausibles mais faux, ce qui pose problème pour un usage d'identification ;
   - **biais de CelebA** (célébrités, plutôt jeunes, majoritairement à la peau claire) : le modèle est moins bon sur d'autres visages ;
   - la **dégradation bicubique est artificielle** : les résultats sont moins bons sur de vraies photos floues.
7. **Codes repris, modifications apportées et usage de l'IA générative** (30 s).

---

## 11. Ressources

### Matériel
- **GPU** : Kaggle (environ 30 h de GPU par semaine, sessions plus stables, conseillé pour les longs entraînements) ou Google Colab (GPU T4, sessions limitées).
- **Stockage** : environ 2 à 3 Go (dataset et poids), Google Drive gratuit suffisant.
- **Démo** : un ordinateur portable standard (inférence sur CPU).

### Logiciels
- Python 3, TensorFlow 2 / Keras
- NumPy, Pillow ou OpenCV, Matplotlib
- `lpips` (+ PyTorch, uniquement pour l'évaluation)
- Gradio (démo)

### Articles
- **SRCNN** : Dong et al., *Image Super-Resolution Using Deep Convolutional Networks*, 2014.
- **SRGAN** : Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network*, CVPR 2017 (article principal).
- **ESRGAN** : Wang et al., *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*, 2018 (pour les perspectives).
- **Compromis perception-distorsion** : Blau & Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018.

### Codes de référence (à citer dans `MODIFICATIONS.md`)
- Exemple officiel Keras : *Image Super-Resolution using an Efficient Sub-Pixel CNN* (keras.io), pour le pixel shuffle et le pipeline.
- GitHub `krasserm/super-resolution` : implémentation SRResNet / SRGAN en TensorFlow 2, entraînée sur DIV2K. **Notre adaptation : CelebA, ×4 en 32→128, générateur allégé.**

### Administratif
- Licence CelebA : recherche non commerciale uniquement.
- Tenir `MODIFICATIONS.md` et `IA_GENERATIVE.md` à jour **dès le début** du projet.
