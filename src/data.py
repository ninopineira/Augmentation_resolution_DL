"""Données : CelebA -> paires (LR 32x32, HR 128x128) et pipeline tf.data.

Conventions utilisées partout dans le projet :
- entrée des modèles : image LR en float32 dans [0, 1] ;
- sortie des modèles et cible : image HR en float32 dans [-1, 1] (le générateur finit par tanh).

Utilisation en ligne de commande (préparation, à faire une seule fois) :
    python -m src.data --racine /content/celeba_brut
"""
import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd
from PIL import Image

import config


# --------------------------------------------------------------------------
# 1. Préparation des paires (exécutée une seule fois, résultat sauvé en .npz)
# --------------------------------------------------------------------------
def trouver_fichiers_celeba(racine):
    """Cherche dans `racine` le dossier des images et les fichiers CSV de CelebA.

    La version Kaggle a l'arborescence img_align_celeba/img_align_celeba/*.jpg,
    mais on cherche de façon robuste au cas où l'archive serait organisée autrement.
    """
    premiere_image = glob.glob(os.path.join(racine, "**", "000001.jpg"), recursive=True)
    if not premiere_image:
        raise FileNotFoundError(f"Aucune image CelebA (000001.jpg) trouvée dans {racine}")
    dossier_images = os.path.dirname(premiere_image[0])

    partition = glob.glob(os.path.join(racine, "**", "list_eval_partition.csv"), recursive=True)
    attributs = glob.glob(os.path.join(racine, "**", "list_attr_celeba.csv"), recursive=True)
    if not partition:
        raise FileNotFoundError("list_eval_partition.csv introuvable")
    return dossier_images, partition[0], (attributs[0] if attributs else None)


def preparer_paire(chemin_image):
    """Fabrique une paire (LR, HR) en uint8 à partir d'une image CelebA 178x218.

    1. recadrage central en carré 178x178 ;
    2. redimensionnement bicubique en 128x128 -> image HR (la cible) ;
    3. réduction bicubique x4 en 32x32 -> image LR (l'entrée du modèle).
    """
    image = Image.open(chemin_image).convert("RGB")
    largeur, hauteur = image.size
    cote = min(largeur, hauteur)
    gauche = (largeur - cote) // 2
    haut = (hauteur - cote) // 2
    image = image.crop((gauche, haut, gauche + cote, haut + cote))

    hr = image.resize((config.HR_SIZE, config.HR_SIZE), Image.BICUBIC)
    lr = hr.resize((config.LR_SIZE, config.LR_SIZE), Image.BICUBIC)
    return np.array(lr), np.array(hr)


def preparer_celeba(racine, dossier_sortie=config.DATA_DIR, phase="final", seed=config.SEED):
    """Prépare les splits train / val / test et les sauve en .npz dans `dossier_sortie`.

    On respecte la partition officielle de CelebA (0 = train, 1 = val, 2 = test),
    puis on tire au hasard (graine fixée) le nombre d'images voulu dans chaque partition.
    Le jeu de test est donc fixé une fois pour toutes.
    """
    dossier_images, csv_partition, csv_attributs = trouver_fichiers_celeba(racine)
    os.makedirs(dossier_sortie, exist_ok=True)
    partition = pd.read_csv(csv_partition)  # colonnes : image_id, partition

    rng = np.random.default_rng(seed)
    tailles = config.SUBSETS[phase]
    for nom_split, code, n_images in zip(["train", "val", "test"], [0, 1, 2], tailles):
        noms = partition.loc[partition["partition"] == code, "image_id"].to_numpy()
        noms = rng.permutation(noms)[:n_images]

        lr = np.zeros((n_images, config.LR_SIZE, config.LR_SIZE, 3), dtype=np.uint8)
        hr = np.zeros((n_images, config.HR_SIZE, config.HR_SIZE, 3), dtype=np.uint8)
        for i, nom in enumerate(noms):
            lr[i], hr[i] = preparer_paire(os.path.join(dossier_images, nom))
            if (i + 1) % 2000 == 0:
                print(f"  {nom_split} : {i + 1}/{n_images} images")

        chemin = os.path.join(dossier_sortie, f"{nom_split}.npz")
        np.savez(chemin, lr=lr, hr=hr, noms=noms)
        print(f"{nom_split} : {n_images} paires sauvées dans {chemin}")

    # Les attributs (lunettes, âge...) serviront à analyser les cas d'échec.
    if csv_attributs is not None:
        shutil.copy(csv_attributs, os.path.join(dossier_sortie, "list_attr_celeba.csv"))


# --------------------------------------------------------------------------
# 2. Chargement et pipeline tf.data (utilisés par l'entraînement et l'évaluation)
# --------------------------------------------------------------------------
def charger_split(nom_split, phase="final", dossier=config.DATA_DIR):
    """Charge un split ('train', 'val' ou 'test') en mémoire.

    En phase 'test', on ne garde que les premières images (voir config.SUBSETS).
    Retourne (lr, hr, noms) en uint8.
    """
    donnees = np.load(os.path.join(dossier, f"{nom_split}.npz"), allow_pickle=True)
    n = config.SUBSETS[phase][["train", "val", "test"].index(nom_split)]
    return donnees["lr"][:n], donnees["hr"][:n], donnees["noms"][:n]


def vers_float(lr, hr):
    """Convertit une paire uint8 en float : LR dans [0, 1], HR dans [-1, 1]."""
    import tensorflow as tf
    lr = tf.cast(lr, tf.float32) / 255.0
    hr = tf.cast(hr, tf.float32) / 127.5 - 1.0
    return lr, hr


def retournement_aleatoire(lr, hr):
    """Augmentation : miroir horizontal, appliqué en même temps à LR et HR."""
    import tensorflow as tf
    if tf.random.uniform([]) < 0.5:
        return tf.image.flip_left_right(lr), tf.image.flip_left_right(hr)
    return lr, hr


def creer_dataset(lr, hr, batch_size=config.BATCH_SIZE, entrainement=False):
    """Construit un tf.data.Dataset de paires (LR, HR) en float, par batchs.

    En entraînement : mélange + miroir aléatoire, et on jette le dernier batch
    incomplet (les batchs gardent tous la même taille, ce qui stabilise la BatchNorm).
    Les tableaux sont déjà en mémoire, donc pas besoin de .cache().
    """
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((lr, hr))
    if entrainement:
        ds = ds.shuffle(min(len(lr), config.SHUFFLE_BUFFER), seed=config.SEED,
                        reshuffle_each_iteration=True)
        ds = ds.map(retournement_aleatoire, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(vers_float, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=entrainement)
    return ds.prefetch(tf.data.AUTOTUNE)


def hr_vers_01(x):
    """Ramène une image de [-1, 1] vers [0, 1] (avec écrêtage), pour les métriques et l'affichage."""
    import tensorflow as tf
    return tf.clip_by_value((x + 1.0) / 2.0, 0.0, 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prépare les paires LR/HR de CelebA.")
    parser.add_argument("--racine", default=config.RAW_CELEBA_DIR,
                        help="dossier où CelebA brut a été téléchargé/décompressé")
    parser.add_argument("--phase", default="final", choices=list(config.SUBSETS))
    args = parser.parse_args()
    preparer_celeba(args.racine, phase=args.phase)
