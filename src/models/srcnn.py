"""SRCNN (Dong et al., 2014) : le CNN de référence « type TP ».

Principe : on agrandit d'abord l'image LR en bicubique (x4), puis 3 convolutions
corrigent ce résultat flou : extraction de motifs (9x9), correspondance non linéaire (1x1),
reconstruction (5x5).

Différences avec l'article :
- padding 'same' (l'article utilise 'valid', ce qui rogne les bords) ;
- l'agrandissement bicubique est fait dans le modèle (couche AgrandissementBicubique),
  pour que tous nos modèles aient la même interface : LR [0, 1] -> HR [-1, 1].
"""
import tensorflow as tf
from tensorflow.keras import layers, Model

import config


class AgrandissementBicubique(layers.Layer):
    """Agrandit une image d'un facteur `facteur` par interpolation bicubique."""

    def __init__(self, facteur=config.SCALE, **kwargs):
        super().__init__(**kwargs)
        self.facteur = facteur

    def call(self, x):
        hauteur = tf.shape(x)[1] * self.facteur
        largeur = tf.shape(x)[2] * self.facteur
        return tf.image.resize(x, [hauteur, largeur], method="bicubic")


def construire_srcnn():
    """Construit SRCNN. Entrée : LR dans [0, 1] (taille quelconque). Sortie : HR dans [-1, 1]."""
    entree = layers.Input(shape=(None, None, 3))
    x = AgrandissementBicubique()(entree)
    x = layers.Rescaling(2.0, offset=-1.0)(x)                       # [0, 1] -> [-1, 1]
    x = layers.Conv2D(64, 9, padding="same", activation="relu")(x)  # extraction de motifs
    x = layers.Conv2D(32, 1, padding="same", activation="relu")(x)  # correspondance non linéaire
    sortie = layers.Conv2D(3, 5, padding="same")(x)                 # reconstruction (linéaire)
    return Model(entree, sortie, name="srcnn")
