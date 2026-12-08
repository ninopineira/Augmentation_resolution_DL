"""Métriques de fidélité au pixel : PSNR et SSIM (TensorFlow).

Les deux sont calculées sur des images RGB ramenées dans [0, 1], identiquement pour
toutes les méthodes. LPIPS (PyTorch) est isolé dans src/evaluate.py.
"""
import tensorflow as tf

from src.data import hr_vers_01


def psnr(y_vrai, y_predit):
    """PSNR en dB entre deux batchs d'images dans [-1, 1]. Plus c'est haut, mieux c'est.

    Son nom « psnr » donne la colonne « val_psnr » dans les historiques Keras.
    """
    return tf.image.psnr(hr_vers_01(y_vrai), hr_vers_01(y_predit), max_val=1.0)


def ssim(y_vrai, y_predit):
    """SSIM (entre 0 et 1) entre deux batchs d'images dans [-1, 1]. Plus c'est haut, mieux c'est."""
    return tf.image.ssim(hr_vers_01(y_vrai), hr_vers_01(y_predit), max_val=1.0)
