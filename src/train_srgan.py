"""Entraîne SRGAN (étape 2) à partir des poids du SRResNet pré-entraîné.

À chaque batch :
  1. le générateur G produit sr = G(lr) ;
  2. le discriminateur D note les vraies images hr et les images générées sr ;
  3. D est mis à jour pour mieux distinguer vrai / généré ;
  4. G est mis à jour pour minimiser  perte de contenu VGG + 1e-3 x perte adverse,
     c'est-à-dire ressembler à hr dans l'espace des features VGG tout en trompant D.

    python -m src.train_srgan --phase test
    python -m src.train_srgan --phase final

Boucle d'entraînement inspirée de https://github.com/krasserm/super-resolution
(model/srgan.py et train.py, licence Apache 2.0). Modifications : réécriture commentée,
CelebA 32->128, reprise après coupure, historique CSV et aperçus à chaque époque.
"""
import argparse
import csv
import json
import os
import shutil
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

import config
from src.data import charger_split, creer_dataset
from src.losses import (construire_vgg, perte_adverse_generateur, perte_contenu_vgg,
                        perte_discriminateur)
from src.metriques import psnr
from src.models.discriminator import construire_discriminateur
from src.models.srresnet import construire_srresnet
from src.visualize import sauver_apercu


def main(phase, epochs, init, recommencer):
    config.set_seeds()
    config.configurer_gpu()

    nom_run = f"srgan_{phase}"
    dossier_ckpt = os.path.join(config.CHECKPOINT_DIR, nom_run)
    dossier_res = os.path.join(config.RESULTS_DIR, nom_run)
    if recommencer:
        shutil.rmtree(dossier_ckpt, ignore_errors=True)
        shutil.rmtree(dossier_res, ignore_errors=True)
    os.makedirs(dossier_ckpt, exist_ok=True)
    os.makedirs(dossier_res, exist_ok=True)

    # ---------------- Données ----------------
    lr_train, hr_train, _ = charger_split("train", phase)
    lr_val, hr_val, _ = charger_split("val", phase)
    ds_train = creer_dataset(lr_train, hr_train, entrainement=True)
    ds_val = creer_dataset(lr_val, hr_val)
    print(f"{len(lr_train)} images d'entraînement, {len(lr_val)} de validation")

    # ---------------- Modèles et optimiseurs ----------------
    generateur = construire_srresnet()
    discriminateur = construire_discriminateur()
    vgg = construire_vgg()
    opt_g = keras.optimizers.Adam(config.LEARNING_RATE, beta_1=config.BETA_1)
    opt_d = keras.optimizers.Adam(config.LEARNING_RATE, beta_1=config.BETA_1)

    # ---------------- Initialisation ou reprise ----------------
    epoque_depart = 0
    chemin_etat = os.path.join(dossier_ckpt, "etat.json")
    if os.path.exists(chemin_etat):
        with open(chemin_etat) as f:
            epoque_depart = json.load(f)["epoque"]
        generateur.load_weights(os.path.join(dossier_ckpt, "generateur.weights.h5"))
        discriminateur.load_weights(os.path.join(dossier_ckpt, "discriminateur.weights.h5"))
        print(f"Reprise à l'époque {epoque_depart}")
    else:
        if not os.path.exists(init):
            raise FileNotFoundError(f"Poids SRResNet introuvables : {init}. "
                                    "Lancer d'abord src.train_srresnet.")
        generateur.load_weights(init)
        print(f"Générateur initialisé avec {init}")
        with open(os.path.join(dossier_res, "config_run.json"), "w") as f:
            json.dump({"nom": nom_run, "phase": phase, "epochs": epochs, "init": init,
                       "batch_size": config.BATCH_SIZE, "learning_rate": config.LEARNING_RATE,
                       "adv_weight": config.ADV_WEIGHT, "vgg_layer": config.VGG_LAYER,
                       "seed": config.SEED}, f, indent=2)

    if epoque_depart >= epochs:
        print("Entraînement déjà terminé.")
        return

    # ---------------- Une étape d'entraînement ----------------
    @tf.function
    def etape(lr, hr):
        with tf.GradientTape() as tape_g, tf.GradientTape() as tape_d:
            sr = generateur(lr, training=True)
            logits_vrais = discriminateur(hr, training=True)
            logits_faux = discriminateur(sr, training=True)

            perte_contenu = perte_contenu_vgg(vgg, hr, sr)
            perte_adv = perte_adverse_generateur(logits_faux)
            perte_g = perte_contenu + config.ADV_WEIGHT * perte_adv
            perte_d = perte_discriminateur(logits_vrais, logits_faux)

        # Chaque réseau n'est mis à jour qu'avec le gradient de sa propre perte.
        grads_d = tape_d.gradient(perte_d, discriminateur.trainable_variables)
        opt_d.apply_gradients(zip(grads_d, discriminateur.trainable_variables))
        grads_g = tape_g.gradient(perte_g, generateur.trainable_variables)
        opt_g.apply_gradients(zip(grads_g, generateur.trainable_variables))

        # Proportion de vraies images reconnues comme vraies par D (pour le suivi).
        precision_d = tf.reduce_mean(tf.cast(logits_vrais > 0, tf.float32))
        return perte_g, perte_d, perte_contenu, perte_adv, precision_d

    # ---------------- Boucle sur les époques ----------------
    chemin_csv = os.path.join(dossier_res, "historique.csv")
    colonnes = ["epoch", "perte_g", "perte_d", "perte_contenu", "perte_adv",
                "precision_d", "val_psnr", "duree_s"]
    if not os.path.exists(chemin_csv):
        with open(chemin_csv, "w", newline="") as f:
            csv.writer(f).writerow(colonnes)

    epoque_decroissance = int(config.SRGAN_LR_DECAY_AT * epochs)
    for epoque in range(epoque_depart, epochs):
        # Learning rate divisé par 10 en deuxième moitié d'entraînement (comme dans l'article).
        lr_courant = config.LEARNING_RATE if epoque < epoque_decroissance else config.LEARNING_RATE / 10
        opt_g.learning_rate.assign(lr_courant)
        opt_d.learning_rate.assign(lr_courant)

        debut = time.time()
        sommes = np.zeros(5)
        n_etapes = 0
        for lr_batch, hr_batch in ds_train:
            valeurs = etape(lr_batch, hr_batch)
            sommes += np.array([float(v) for v in valeurs])
            n_etapes += 1
            if n_etapes % 200 == 0:
                m = sommes / n_etapes
                print(f"  époque {epoque + 1} étape {n_etapes} : perte_g={m[0]:.4f} "
                      f"perte_d={m[1]:.4f} précision_D={m[4]:.2f}")
        moyennes = sommes / n_etapes

        # PSNR de validation (indicatif : pour un GAN, il baisse souvent, c'est normal).
        psnr_val = [psnr(hr_b, generateur(lr_b, training=False)).numpy() for lr_b, hr_b in ds_val]
        psnr_val = float(np.mean(np.concatenate(psnr_val)))
        duree = time.time() - debut
        print(f"Époque {epoque + 1}/{epochs} ({duree:.0f} s) : perte_g={moyennes[0]:.4f} "
              f"perte_d={moyennes[1]:.4f} contenu={moyennes[2]:.4f} adv={moyennes[3]:.3f} "
              f"précision_D={moyennes[4]:.2f} PSNR val={psnr_val:.2f} dB")

        with open(chemin_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoque + 1, *np.round(moyennes, 5), round(psnr_val, 3), round(duree)])

        # Aperçu visuel : il faut surveiller les artefacts, pas seulement les pertes.
        sr_apercu = generateur(lr_val[:4].astype("float32") / 255.0, training=False).numpy()
        sauver_apercu(lr_val[:4], sr_apercu, hr_val[:4],
                      os.path.join(dossier_res, f"apercu_epoque_{epoque + 1:02d}.png"))

        if (epoque + 1) % config.CHECKPOINT_EVERY == 0 or epoque + 1 == epochs:
            generateur.save_weights(os.path.join(dossier_ckpt, "generateur.weights.h5"))
            discriminateur.save_weights(os.path.join(dossier_ckpt, "discriminateur.weights.h5"))
            with open(chemin_etat, "w") as f:
                json.dump({"epoque": epoque + 1}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement de SRGAN.")
    parser.add_argument("--phase", default="test", choices=list(config.SUBSETS))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS["srgan"])
    parser.add_argument("--init", default=None,
                        help="poids SRResNet de départ (par défaut : checkpoints/srresnet_<phase>/meilleur.weights.h5)")
    parser.add_argument("--recommencer", action="store_true",
                        help="ignore et efface les checkpoints existants")
    args = parser.parse_args()
    init = args.init or os.path.join(config.CHECKPOINT_DIR, f"srresnet_{args.phase}",
                                     "meilleur.weights.h5")
    main(args.phase, args.epochs, init, args.recommencer)
