"""Pertes : MSE, perte de contenu perceptuelle (VGG19) et pertes adverses.

La perte VGG suit https://github.com/krasserm/super-resolution (model/srgan.py, Apache 2.0),
avec la mise à l'échelle 1/12,75 des features proposée dans l'article SRGAN.
Modification : nos images sont dans [-1, 1], on les ramène donc à [0, 255] avant le
prétraitement VGG (au lieu de partir de [0, 255]).
"""
import tensorflow as tf
from tensorflow import keras

import config

mse = keras.losses.MeanSquaredError()
entropie_croisee = keras.losses.BinaryCrossentropy(from_logits=True)


def construire_vgg(couche=config.VGG_LAYER):
    """VGG19 pré-entraîné sur ImageNet, coupé à `couche`, et gelé (on ne l'entraîne jamais)."""
    vgg = keras.applications.VGG19(include_top=False, weights="imagenet",
                                   input_shape=(None, None, 3))
    extracteur = keras.Model(vgg.input, vgg.get_layer(couche).output, name="vgg_features")
    extracteur.trainable = False
    return extracteur


def preparer_pour_vgg(x):
    """[-1, 1] -> [0, 255] -> prétraitement VGG (passage RGB->BGR et soustraction de la moyenne ImageNet)."""
    x = (x + 1.0) * 127.5
    return keras.applications.vgg19.preprocess_input(x)


def perte_contenu_vgg(vgg, hr, sr):
    """MSE entre les features VGG de l'image vraie (hr) et de l'image générée (sr)."""
    features_hr = vgg(preparer_pour_vgg(hr), training=False) * config.VGG_SCALE
    features_sr = vgg(preparer_pour_vgg(sr), training=False) * config.VGG_SCALE
    return mse(features_hr, features_sr)


def perte_adverse_generateur(logits_faux):
    """Le générateur veut que D classe ses images comme vraies (étiquette 1)."""
    return entropie_croisee(tf.ones_like(logits_faux), logits_faux)


def perte_discriminateur(logits_vrais, logits_faux):
    """D veut répondre 1 sur les vraies images et 0 sur les images générées."""
    perte_vrais = entropie_croisee(tf.ones_like(logits_vrais), logits_vrais)
    perte_faux = entropie_croisee(tf.zeros_like(logits_faux), logits_faux)
    return perte_vrais + perte_faux
