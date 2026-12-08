# Super-résolution de visages ×4 avec SRGAN (CelebA)

Projet de deep learning, ENSTA 3A SOIA, UE 5.1 (thème : GAN).
On reconstruit un visage **128×128** à partir d'une version **32×32** et on compare quatre méthodes :
bicubique, SRCNN, SRResNet (MSE) et SRGAN. Le détail du projet est dans `SPEC.md`.

## Lancer le projet sur Google Colab (GPU T4)
1. Copier tout le dossier du projet dans Google Drive, par exemple `MyDrive/Projet_SR/`.
2. Ouvrir les notebooks de `notebooks/` dans Colab, dans l'ordre. Dans la première cellule, adapter
   `PROJECT_DIR` si le dossier n'est pas `MyDrive/Projet_SR`.

| Notebook | Contenu | Durée T4 (phase `final`) |
|---|---|---|
| `01_donnees_et_bicubique` | Téléchargement de CelebA, paires LR/HR, référence bicubique | ~10 min |
| `02_srcnn` | Entraînement de SRCNN (MSE) | ~30 min |
| `03_srresnet` | Entraînement de SRResNet (MSE), qui sert aussi à initialiser SRGAN | ~1 h 30 |
| `04_srgan` | Fine-tuning adverse : discriminateur + perte VGG | ~2 h 30 |
| `05_evaluation_et_figures` | PSNR / SSIM / LPIPS / coût sur le test, figures, cas d'échec | ~10 min |
| `06_demo` | Images de secours + démo Gradio (CPU) | — |

Les durées sont des estimations à vérifier lors du premier essai. Les notebooks 02 à 04 ont une variable `PHASE` :
- `"test"` : 5 000 images d'entraînement, pour vérifier que tout marche (quelques minutes) ;
- `"final"` : 30 000 images, pour les résultats de la présentation.

**Coupure de Colab** : relancer la cellule d'entraînement suffit, il reprend à la dernière époque sauvée.

## Organisation du code
```
config.py                 hyperparamètres, chemins, graines (tout est centralisé ici)
src/data.py               CelebA -> paires (LR 32x32, HR 128x128), pipeline tf.data
src/models/srcnn.py       SRCNN
src/models/srresnet.py    générateur SRResNet (8 blocs résiduels, pixel shuffle)
src/models/discriminator.py
src/losses.py             MSE, perte perceptuelle VGG19, pertes adverses
src/metriques.py          PSNR, SSIM
src/entrainement_mse.py   boucle commune SRCNN / SRResNet (model.fit + reprise)
src/train_srcnn.py, src/train_srresnet.py, src/train_srgan.py
src/evaluate.py           tableau des métriques (LPIPS en PyTorch, isolé ici) + coût
src/visualize.py          grilles, zooms, courbes, évaluation humaine
demo/app.py               démo Gradio
notebooks/                exécution sur Colab
```
Chaque script se lance aussi en ligne de commande depuis la racine, par exemple
`python -m src.train_srresnet --phase final --epochs 40`.

## Conventions
- Entrée des modèles : image LR dans [0, 1]. Sortie et cible : image HR dans [-1, 1] (le générateur finit par `tanh`).
- Les métriques sont calculées sur des images RGB ramenées dans [0, 1], identiquement pour toutes les méthodes.
- Sorties : `checkpoints/<modèle>_<phase>/` (poids, état de reprise) et `results/<modèle>_<phase>/`
  (configuration du run, historique CSV, aperçus). Figures finales dans `results/figures_finales/`.

## Codes repris et modifications
Voir `MODIFICATIONS.md`. Usage de l'IA générative : voir `IA_GENERATIVE.md`.

## Données
CelebA (Liu et al., 2015), version « Align & Cropped », téléchargée depuis Kaggle (`jessicali9530/celeba-dataset`).
**Licence : usage de recherche non commercial uniquement.**
