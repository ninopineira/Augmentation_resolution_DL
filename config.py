"""Configuration centrale du projet : chemins, graines aléatoires et hyperparamètres.

Tous les scripts importent ce fichier : pour changer un réglage, on le change ici
(ou on le surcharge en ligne de commande quand le script le permet).
"""
import os
import random

import numpy as np

# --------------------------------------------------------------------------
# Chemins (relatifs à la racine du projet = dossier qui contient ce fichier)
# --------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")             # paires LR/HR prétraitées (.npz)
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")  # poids des modèles
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")       # figures, tableaux, historiques

# Dossier local (hors Drive) où l'on télécharge CelebA brut : plus rapide à lire.
RAW_CELEBA_DIR = "/content/celeba_brut"

# --------------------------------------------------------------------------
# Reproductibilité
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
HR_SIZE = 128              # taille de l'image haute résolution (cible)
SCALE = 4                  # facteur de super-résolution
LR_SIZE = HR_SIZE // SCALE  # 32 : taille de l'image basse résolution (entrée)

# Tailles des sous-ensembles (train, validation, test).
# On prépare une seule fois les données à la taille "final" ; la phase "test"
# n'utilise que les premières images de chaque split.
SUBSETS = {
    "test": (5000, 500, 500),        # premiers essais rapides
    "final": (30000, 1000, 1000),    # résultats de la présentation
}

# Taille du tampon de mélange de tf.data (le split est déjà mélangé à la préparation).
SHUFFLE_BUFFER = 5000

# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------
N_RES_BLOCKS = 8   # blocs résiduels du générateur (16 dans l'article, 8 ici)
N_FILTERS = 64     # nombre de filtres des convolutions du générateur

# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
BETA_1 = 0.9

# Nombre d'époques par défaut (phase "final", ordre de grandeur sur GPU T4).
# En phase "test" (5 000 images), une époque est 6 fois plus courte.
EPOCHS = {
    "srcnn": 20,       # ~30 min
    "srresnet": 40,    # ~1 h 30
    "srgan": 15,       # ~2 h 30
}

# SRGAN : poids de la perte adverse et couche VGG utilisée pour la perte de contenu.
ADV_WEIGHT = 1e-3
VGG_LAYER = "block5_conv4"
# Comme dans l'article SRGAN, on divise les features VGG par 12,75 pour que
# la perte de contenu ait un ordre de grandeur comparable à une MSE sur les pixels.
VGG_SCALE = 1.0 / 12.75
# Le learning rate de SRGAN est divisé par 10 à partir de cette fraction des époques.
SRGAN_LR_DECAY_AT = 0.5

# Sauvegarde d'un checkpoint toutes les N époques (reprise après coupure Colab).
CHECKPOINT_EVERY = 1

# --------------------------------------------------------------------------
# Figures : zones de zoom dans une image HR 128x128 (x0, y0, x1, y1).
# Les visages CelebA sont alignés, donc les yeux sont toujours au même endroit.
# --------------------------------------------------------------------------
ZOOM_BOXES = {
    "yeux": (32, 52, 96, 80),
    "cheveux": (32, 0, 96, 28),
}


def set_seeds(seed=SEED):
    """Fixe les graines de random, numpy et tensorflow pour des runs reproductibles."""
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configurer_gpu():
    """Empêche TensorFlow de réserver toute la mémoire du GPU d'un coup.

    Utile quand PyTorch (LPIPS) partage le GPU avec TensorFlow.
    """
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
