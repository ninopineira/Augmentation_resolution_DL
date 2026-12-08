"""Générateur SRResNet (Ledig et al., 2017), version allégée à 8 blocs résiduels.

Ce réseau sert deux fois :
- seul, entraîné avec la MSE : c'est la référence « SRResNet » ;
- comme générateur de SRGAN, initialisé avec les poids de SRResNet.

Inspiré de https://github.com/krasserm/super-resolution (model/srgan.py, licence Apache 2.0)
et de l'exemple Keras « Image Super-Resolution using an Efficient Sub-Pixel CNN »
(https://keras.io/examples/vision/super_resolution_sub_pixel/) pour le pixel shuffle.
Modifications : réécriture complète commentée, 8 blocs au lieu de 16, entrée LR dans [0, 1]
sans couche de normalisation par la moyenne de DIV2K, sortie tanh dans [-1, 1].
"""
import tensorflow as tf
from tensorflow.keras import layers, Model

import config


class PixelShuffle(layers.Layer):
    """Sur-échantillonnage « sub-pixel » (Shi et al., 2016).

    Réorganise un tenseur (H, W, C * f^2) en (H * f, W * f, C) : les canaux en trop
    deviennent des pixels. C'est plus net et moins coûteux qu'une convolution transposée.
    """

    def __init__(self, facteur=2, **kwargs):
        super().__init__(**kwargs)
        self.facteur = facteur

    def call(self, x):
        return tf.nn.depth_to_space(x, self.facteur)


def bloc_residuel(x, filtres):
    """Conv 3x3 -> BN -> PReLU -> Conv 3x3 -> BN, puis on ajoute l'entrée (connexion résiduelle)."""
    y = layers.Conv2D(filtres, 3, padding="same")(x)
    y = layers.BatchNormalization()(y)
    y = layers.PReLU(shared_axes=[1, 2])(y)  # une pente apprise par canal
    y = layers.Conv2D(filtres, 3, padding="same")(y)
    y = layers.BatchNormalization()(y)
    return layers.Add()([x, y])


def bloc_agrandissement(x, filtres):
    """Agrandit x2 : Conv 3x3 (4 x filtres) -> pixel shuffle (x2) -> PReLU."""
    x = layers.Conv2D(filtres * 4, 3, padding="same")(x)
    x = PixelShuffle(2)(x)
    return layers.PReLU(shared_axes=[1, 2])(x)


def construire_srresnet(n_blocs=config.N_RES_BLOCKS, filtres=config.N_FILTERS):
    """Construit le générateur. Entrée : LR dans [0, 1]. Sortie : HR (x4) dans [-1, 1].

    La taille d'entrée est libre (réseau entièrement convolutif) : 32x32 -> 128x128
    pour CelebA, mais on peut aussi l'appliquer à une autre image dans la démo.
    """
    entree = layers.Input(shape=(None, None, 3))

    x = layers.Conv2D(filtres, 9, padding="same")(entree)
    x = layers.PReLU(shared_axes=[1, 2])(x)
    debut = x  # gardé pour la connexion résiduelle globale

    for _ in range(n_blocs):
        x = bloc_residuel(x, filtres)

    x = layers.Conv2D(filtres, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([debut, x])

    x = bloc_agrandissement(x, filtres)  # 32 -> 64
    x = bloc_agrandissement(x, filtres)  # 64 -> 128

    sortie = layers.Conv2D(3, 9, padding="same", activation="tanh")(x)
    return Model(entree, sortie, name=f"srresnet_{n_blocs}blocs")
