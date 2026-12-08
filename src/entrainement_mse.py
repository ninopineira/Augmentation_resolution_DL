"""Entraînement commun à SRCNN et SRResNet : perte MSE, avec model.fit de Keras.

Gère la reprise après une coupure Colab : à chaque époque on sauve les poids
(dernier.weights.h5) et le numéro d'époque (etat.json). Relancer le même script
reprend là où il s'était arrêté.

Limite assumée : l'état de l'optimiseur Adam n'est pas sauvegardé (seulement les poids).
À la reprise, Adam repart de moments nuls, ce qui a un effet négligeable ici.
"""
import json
import os
import shutil

from tensorflow import keras

import config
from src.data import charger_split, creer_dataset
from src.metriques import psnr, ssim


class SauvegardeCheckpoint(keras.callbacks.Callback):
    """Sauve le dernier modèle, le meilleur modèle (PSNR de validation) et l'époque atteinte."""

    def __init__(self, dossier, meilleur_psnr=-1.0, tous_les=config.CHECKPOINT_EVERY):
        super().__init__()
        self.dossier = dossier
        self.meilleur_psnr = meilleur_psnr
        self.tous_les = tous_les

    def on_epoch_end(self, epoch, logs=None):
        val_psnr = float(logs["val_psnr"])
        if val_psnr > self.meilleur_psnr:
            self.meilleur_psnr = val_psnr
            self.model.save_weights(os.path.join(self.dossier, "meilleur.weights.h5"))
        if (epoch + 1) % self.tous_les == 0:
            self.model.save_weights(os.path.join(self.dossier, "dernier.weights.h5"))
            with open(os.path.join(self.dossier, "etat.json"), "w") as f:
                json.dump({"epoque": epoch + 1, "meilleur_psnr": self.meilleur_psnr}, f)


def entrainer_mse(modele, nom, phase, epochs, recommencer=False, jit_compile="auto"):
    """Entraîne `modele` avec la MSE et sauve tout sous checkpoints/<nom>_<phase>/ et results/<nom>_<phase>/.

    Le nom du dossier contient la phase pour que les essais rapides ('test')
    n'écrasent pas les runs de la présentation ('final').
    jit_compile : compilation XLA de l'étape d'entraînement ("auto" = Keras décide, plus rapide
    sur GPU). Mettre False pour un modèle contenant une opération non gérée par XLA.
    """
    dossier_ckpt = os.path.join(config.CHECKPOINT_DIR, f"{nom}_{phase}")
    dossier_res = os.path.join(config.RESULTS_DIR, f"{nom}_{phase}")
    if recommencer:
        shutil.rmtree(dossier_ckpt, ignore_errors=True)
        shutil.rmtree(dossier_res, ignore_errors=True)
    os.makedirs(dossier_ckpt, exist_ok=True)
    os.makedirs(dossier_res, exist_ok=True)

    # Données
    lr_train, hr_train, _ = charger_split("train", phase)
    lr_val, hr_val, _ = charger_split("val", phase)
    ds_train = creer_dataset(lr_train, hr_train, entrainement=True)
    ds_val = creer_dataset(lr_val, hr_val)
    print(f"{len(lr_train)} images d'entraînement, {len(lr_val)} de validation")

    modele.compile(
        optimizer=keras.optimizers.Adam(config.LEARNING_RATE, beta_1=config.BETA_1),
        loss="mse",
        # Noms explicites : les colonnes de l'historique s'appellent psnr, val_psnr, ssim, val_ssim.
        metrics=[keras.metrics.MeanMetricWrapper(psnr, name="psnr"),
                 keras.metrics.MeanMetricWrapper(ssim, name="ssim")],
        jit_compile=jit_compile,
    )
    modele.summary()

    # Reprise éventuelle
    epoque_depart, meilleur_psnr = 0, -1.0
    chemin_etat = os.path.join(dossier_ckpt, "etat.json")
    if os.path.exists(chemin_etat):
        with open(chemin_etat) as f:
            etat = json.load(f)
        epoque_depart, meilleur_psnr = etat["epoque"], etat["meilleur_psnr"]
        modele.load_weights(os.path.join(dossier_ckpt, "dernier.weights.h5"))
        print(f"Reprise à l'époque {epoque_depart} (meilleur PSNR val : {meilleur_psnr:.2f} dB)")

    if epoque_depart >= epochs:
        print("Entraînement déjà terminé.")
        return

    # Sauvegarde de la configuration du run (traçabilité)
    with open(os.path.join(dossier_res, "config_run.json"), "w") as f:
        json.dump({"nom": nom, "phase": phase, "epochs": epochs, "batch_size": config.BATCH_SIZE,
                   "learning_rate": config.LEARNING_RATE, "seed": config.SEED,
                   "n_parametres": modele.count_params()}, f, indent=2)

    modele.fit(
        ds_train,
        validation_data=ds_val,
        epochs=epochs,
        initial_epoch=epoque_depart,
        callbacks=[
            # L'historique en premier : il est écrit même si la sauvegarde échoue ensuite.
            keras.callbacks.CSVLogger(os.path.join(dossier_res, "historique.csv"), append=True),
            SauvegardeCheckpoint(dossier_ckpt, meilleur_psnr),
        ],
        verbose=2,  # une ligne par époque : lisible dans Colab
    )
