# Codes repris ou adaptés, et modifications apportées

Aucun fichier n'a été copié tel quel. Le code a été réécrit, mais certaines parties suivent de près les
implémentations ci-dessous. Chaque fichier concerné le signale dans son en-tête.

## 1. krasserm/super-resolution (TensorFlow 2, licence Apache 2.0)
Dépôt : https://github.com/krasserm/super-resolution

| Notre fichier | Partie reprise | Modifications |
|---|---|---|
| `src/models/srresnet.py` | Architecture du générateur SRResNet (`model/srgan.py`) | 8 blocs résiduels au lieu de 16 ; entrée dans [0, 1] sans normalisation par la moyenne de DIV2K ; sortie `tanh` dans [-1, 1] ; PReLU partagé sur les axes spatiaux ; commentaires en français |
| `src/models/discriminator.py` | Architecture du discriminateur (`model/srgan.py`) | Entrée 128×128 (au lieu de 96×96) ; sortie en logit (pas de sigmoïde) avec `from_logits=True` |
| `src/losses.py` | Perte de contenu VGG avec division des features par 12,75 | Images en [-1, 1] ramenées à [0, 255] avant `preprocess_input` |
| `src/train_srgan.py` | Principe de l'étape d'entraînement (deux `GradientTape`, mise à jour de D puis de G) | CelebA 32→128 ; reprise après coupure (poids + époque) ; historique CSV ; précision de D ; aperçus PNG à chaque époque ; learning rate divisé par 10 à mi-parcours |

## 2. Exemple Keras : « Image Super-Resolution using an Efficient Sub-Pixel CNN »
Lien : https://keras.io/examples/vision/super_resolution_sub_pixel/

| Notre fichier | Partie reprise | Modifications |
|---|---|---|
| `src/models/srresnet.py` | Sur-échantillonnage par `tf.nn.depth_to_space` (pixel shuffle) | Placé dans une couche Keras `PixelShuffle` (nécessaire avec Keras 3), utilisé dans les blocs ×2 de SRResNet |

## 3. Articles dont l'architecture est réimplémentée (sans code repris)
- SRCNN : Dong et al., 2014 (`src/models/srcnn.py`). Différences : padding `same`, agrandissement bicubique intégré au modèle.
- SRGAN : Ledig et al., CVPR 2017 (architecture, pertes, poids 10⁻³ de la perte adverse).

## 4. Bibliothèques utilisées sans modification
- `lpips` (https://github.com/richzhang/PerceptualSimilarity) : métrique LPIPS (AlexNet), dans `src/evaluate.py`.
- VGG19 pré-entraîné ImageNet de `tf.keras.applications`.
- Gradio pour la démo.

## Adaptation aux données
Les implémentations de référence travaillent sur DIV2K (photos variées, patchs 96×96). Nous utilisons
**CelebA** (visages alignés) avec des paires 32×32 → 128×128 fabriquées par recadrage central et réduction bicubique.
