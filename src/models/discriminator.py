"""Discriminateur de SRGAN (Ledig et al., 2017).

Il reçoit une image HR 128x128 (vraie ou générée) dans [-1, 1] et renvoie un logit :
positif = « je pense que c'est une vraie photo », négatif = « image générée ».

Inspiré de https://github.com/krasserm/super-resolution (model/srgan.py, licence Apache 2.0).
Modifications : réécriture commentée, entrée 128x128 au lieu de 96x96, sortie en logit
(pas de sigmoïde : la perte utilise from_logits=True, plus stable numériquement).
"""
from tensorflow.keras import layers, Model

import config


def bloc_discriminateur(x, filtres, stride, batch_norm=True):
    """Conv 3x3 (stride 1 ou 2) -> BatchNorm (optionnelle) -> LeakyReLU(0,2)."""
    x = layers.Conv2D(filtres, 3, strides=stride, padding="same")(x)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    return layers.LeakyReLU(0.2)(x)


def construire_discriminateur(taille=config.HR_SIZE):
    """8 convolutions (64 -> 512 filtres, stride 2 une fois sur deux), puis 2 couches denses."""
    entree = layers.Input(shape=(taille, taille, 3))

    x = bloc_discriminateur(entree, 64, 1, batch_norm=False)  # 128x128
    x = bloc_discriminateur(x, 64, 2)                          # 64x64
    x = bloc_discriminateur(x, 128, 1)
    x = bloc_discriminateur(x, 128, 2)                         # 32x32
    x = bloc_discriminateur(x, 256, 1)
    x = bloc_discriminateur(x, 256, 2)                         # 16x16
    x = bloc_discriminateur(x, 512, 1)
    x = bloc_discriminateur(x, 512, 2)                         # 8x8

    x = layers.Flatten()(x)
    x = layers.Dense(1024)(x)
    x = layers.LeakyReLU(0.2)(x)
    sortie = layers.Dense(1)(x)  # logit
    return Model(entree, sortie, name="discriminateur")
