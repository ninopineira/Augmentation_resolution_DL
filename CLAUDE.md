# Projet Deep Learning (ENSTA 3A SOIA, UE 5.1) : super-résolution par GAN léger

## Contexte
- Projet en binôme, sujet **GAN** (voir `Biblio/` : Goodfellow 2014, DCGAN (Radford 2015), revue des GAN, C3-GAN, tutos dans `Biblio/tuto_github.txt`).
- Notre application : **super-résolution d'image (×4 par défaut) par GAN**, avec un **générateur le plus petit possible**.
- Question centrale : *jusqu'où peut-on réduire le générateur d'un SRGAN (paramètres, FLOPs, temps d'inférence) tout en gardant une qualité de reconstruction et une qualité perceptuelle proches du modèle de référence ?*
- Références à ajouter dans `Biblio/` : SRGAN (Ledig et al., CVPR 2017, arXiv:1609.04802), ESRGAN (Wang et al., 2018, arXiv:1809.00219), SRCNN (Dong et al., 2014), ESPCN (Shi et al., 2016, sub-pixel convolution), éventuellement un modèle de SR léger (FSRCNN, IMDN).

## Calendrier (2026)
| Semaine | Dates | Objectif |
|---|---|---|
| S47 | 16–20 nov. | Choix du sujet, étude de la biblio et des données, déclaration du groupe |
| S48 | 23–27 nov. | Pipeline données (patchs LR/HR) + baselines bicubique et SRCNN + générateur entraîné en L1 |
| S50 | 7–11 déc. | Fine-tuning adversarial, variantes de taille, métriques, plan de la présentation |
| S51 | 14–18 déc. | Soutenance de 15 min + démo, puis dépôt des slides et du code |

## Plan expérimental (à respecter)
1. **Données** :
   - Entraînement sur des **patchs** (HR 96×96 → LR 24×24, dégradation bicubique) extraits de DIV2K (ou d'un sous-ensemble).
   - Évaluation sur les benchmarks standards : Set5, Set14, BSD100.
   - Bonus « données différentes des références » : un jeu de données spécifique à un domaine (images satellites, médicales, visages…), à choisir par le binôme.
2. **Méthodes de référence (obligatoires)** :
   - (a) interpolation **bicubique** (référence minimale),
   - (b) **SRCNN**, le CNN simple le plus proche du TP,
   - (c) un **SRResNet** entraîné en L1/MSE seule (générateur sans GAN),
   - (d) un **SRGAN** de taille « standard », qui sert de point de comparaison haut.
3. **Notre méthode** : un générateur SRGAN **allégé**. Leviers possibles : moins de blocs résiduels, des canaux plus étroits, des convolutions séparables en profondeur, l'upsampling par sub-pixel (PixelShuffle), et éventuellement la distillation depuis le grand modèle.
4. **Entraînement en 2 phases** (pour gagner du temps et stabiliser) : pré-entraînement du générateur en L1, puis fine-tuning avec une perte combinant le terme adversarial, une perte perceptuelle (features VGG) et L1.
5. **Métriques chiffrées** :
   - Qualité : **PSNR** et **SSIM** (sur le canal Y, en rognant les bords, selon la convention de la littérature) et **LPIPS** pour la qualité perceptuelle.
   - Coût : **nombre de paramètres**, **FLOPs/MACs**, **temps d'inférence** (CPU et GPU) et taille du fichier (Mo).
6. **Livrable phare** : la courbe *taille du générateur ↔ qualité* (PSNR et LPIPS), avec des comparaisons visuelles en zoom sur des détails.

## Contraintes du cours
- Comparer à au moins une méthode de référence, avec des métriques chiffrées.
- **Citer** tout code repris (lien du dépôt d'origine) et **indiquer clairement les modifications** : en en-tête de chaque fichier concerné, plus une section dans le README.
- L'usage d'IA générative est autorisé mais **doit être signalé dans la présentation** : tenir à jour `AI_USAGE.md` (ce que l'IA a produit, ce qui a été modifié).
- **Les deux membres doivent pouvoir expliquer tout le code** : du code simple, lisible et commenté plutôt que de l'astucieux. Pas d'abstractions inutiles.
- Entraînements compatibles avec les séances : petits modèles, patchs, sous-ensembles de DIV2K, quelques minutes par run pour les tests.
- La présentation doit couvrir : le problème, les données, le principe de la méthode, les résultats et leurs **limites**.

## Conventions techniques
- Framework : **PyTorch** (la plupart des implémentations SRGAN/ESRGAN sont en PyTorch). À confirmer par le binôme.
- Seeds fixées. Chaque run sauvegarde sa config, ses métriques (CSV/JSON), ses checkpoints et des images de comparaison dans `results/<nom_run>/`.
- Arborescence visée :
  ```
  Biblio/        articles + tutos
  src/           data.py, models.py (SRCNN, G, D), train.py, evaluate.py, metrics.py, profile.py
  notebooks/     exploration et figures
  results/       sorties des runs (ignorées par git sauf les figures finales)
  demo/          démo pour la soutenance (image LR → bicubique vs petit SRGAN vs grand SRGAN)
  ```
- Une expérience = un script lançable en ligne de commande avec arguments (pas de valeurs codées en dur dans les notebooks).

## Pièges connus à surveiller
- **Compromis perception–distorsion** : un GAN fait souvent *baisser* le PSNR tout en rendant l'image plus nette (meilleur LPIPS). Ce n'est pas un bug ; il faut l'expliquer avec les deux types de métriques.
- Hallucination de détails : le GAN invente des textures plausibles mais fausses. C'est une limite à montrer, critique en imagerie médicale ou satellite.
- Dégradation bicubique ≠ images basse résolution réelles (flou, bruit, compression) : un modèle entraîné en bicubique généralise mal aux vraies photos (voir Real-ESRGAN). C'est à mentionner dans les limites.
- Calcul de PSNR/SSIM : canal Y, bords rognés, mêmes images pour toutes les méthodes. Sinon la comparaison avec la littérature est fausse.
- Instabilité du GAN : toujours partir du générateur pré-entraîné en L1, garder un faible poids sur la perte adversariale et surveiller les artefacts visuels, pas seulement les losses.
- Comparer à budget égal (mêmes données, même nombre d'itérations) et mesurer le temps d'inférence sur la même machine.

## Spécification du projet
@SPEC.md
