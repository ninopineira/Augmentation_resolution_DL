"""Évaluation de toutes les méthodes sur un même jeu d'images : PSNR, SSIM, LPIPS et coût.

    python -m src.evaluate --split val  --phase test                  # pendant le développement
    python -m src.evaluate --split test --phase final                 # tableau final (une seule fois)
    python -m src.evaluate --split val  --phase test --methodes bicubique

Sorties dans results/evaluation_<split>_<phase>/ :
- metriques_par_image.csv : une ligne par (méthode, image) ;
- tableau.csv             : moyenne et écart-type par méthode + coût (paramètres, temps) ;
- predictions.npz         : images produites par chaque méthode (pour les figures et la démo).

Règles pour une comparaison honnête : mêmes images pour toutes les méthodes, images
ramenées dans [0, 1] de la même façon, temps mesurés sur la même machine.
LPIPS (package `lpips`, PyTorch, réseau AlexNet) est la seule partie en PyTorch du projet.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf

import config
from src.data import charger_split
from src.metriques import psnr, ssim
from src.models.srcnn import construire_srcnn
from src.models.srresnet import construire_srresnet
from src.visualize import vers_uint8

METHODES = ["bicubique", "srcnn", "srresnet", "srgan"]


# --------------------------------------------------------------------------
# Chargement des méthodes
# --------------------------------------------------------------------------
def chemin_poids(methode, phase):
    """Fichier de poids utilisé pour chaque méthode.

    SRCNN et SRResNet : le meilleur modèle selon le PSNR de validation.
    SRGAN : le dernier modèle (le PSNR n'est pas le bon critère pour un GAN).
    """
    return {
        "srcnn": os.path.join(config.CHECKPOINT_DIR, f"srcnn_{phase}", "meilleur.weights.h5"),
        "srresnet": os.path.join(config.CHECKPOINT_DIR, f"srresnet_{phase}", "meilleur.weights.h5"),
        "srgan": os.path.join(config.CHECKPOINT_DIR, f"srgan_{phase}", "generateur.weights.h5"),
    }.get(methode)


def construire_methode(methode, phase):
    """Retourne le modèle Keras de la méthode avec ses poids, ou None pour la bicubique."""
    if methode == "bicubique":
        return None
    modele = construire_srcnn() if methode == "srcnn" else construire_srresnet()
    modele.load_weights(chemin_poids(methode, phase))
    return modele


def bicubique(lr):
    """Référence sans apprentissage : agrandissement bicubique x4. LR [0, 1] -> HR [-1, 1]."""
    taille = [lr.shape[1] * config.SCALE, lr.shape[2] * config.SCALE]
    return tf.image.resize(lr, taille, method="bicubic") * 2.0 - 1.0


def predire(modele, lr, taille_batch=64):
    """Applique une méthode à des images LR uint8. Retourne des images float dans [-1, 1]."""
    sorties = []
    for i in range(0, len(lr), taille_batch):
        x = tf.constant(lr[i:i + taille_batch], dtype=tf.float32) / 255.0
        y = bicubique(x) if modele is None else modele(x, training=False)
        sorties.append(np.clip(np.asarray(y), -1.0, 1.0))
    return np.concatenate(sorties)


# --------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------
def calculer_lpips(sr, hr, taille_batch=50):
    """Distance LPIPS (AlexNet) image par image. sr et hr : float dans [-1, 1], format (N, H, W, 3)."""
    import lpips
    import torch

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    reseau = lpips.LPIPS(net="alex", verbose=False).to(appareil)
    distances = []
    with torch.no_grad():
        for i in range(0, len(sr), taille_batch):
            # LPIPS attend des tenseurs (N, 3, H, W) dans [-1, 1]
            a = torch.from_numpy(sr[i:i + taille_batch]).permute(0, 3, 1, 2).float().to(appareil)
            b = torch.from_numpy(hr[i:i + taille_batch]).permute(0, 3, 1, 2).float().to(appareil)
            distances.append(reseau(a, b).flatten().cpu().numpy())
    return np.concatenate(distances)


def mesurer_temps(methode, phase, appareil, n_repetitions=30):
    """Temps médian (ms) pour super-résoudre UNE image 32x32 sur `appareil` ('/CPU:0' ou '/GPU:0')."""
    with tf.device(appareil):
        modele = construire_methode(methode, phase)  # poids créés sur cet appareil
        x = tf.random.uniform((1, config.LR_SIZE, config.LR_SIZE, 3))
        temps = []
        for k in range(n_repetitions + 5):
            debut = time.perf_counter()
            y = bicubique(x) if modele is None else modele(x, training=False)
            _ = y.numpy()  # force la fin du calcul (important sur GPU)
            if k >= 5:     # les 5 premiers appels servent d'échauffement
                temps.append(time.perf_counter() - debut)
    return 1000 * float(np.median(temps))


def mesurer_cout(methode, phase):
    """Nombre de paramètres, taille du fichier de poids et temps d'inférence CPU / GPU."""
    modele = construire_methode(methode, phase)
    cout = {
        "n_parametres": 0 if modele is None else modele.count_params(),
        "taille_Mo": 0.0 if modele is None else os.path.getsize(chemin_poids(methode, phase)) / 1e6,
        "temps_cpu_ms": mesurer_temps(methode, phase, "/CPU:0"),
    }
    if tf.config.list_physical_devices("GPU"):
        cout["temps_gpu_ms"] = mesurer_temps(methode, phase, "/GPU:0")
    return cout


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def evaluer(split, phase, methodes):
    config.configurer_gpu()
    dossier = os.path.join(config.RESULTS_DIR, f"evaluation_{split}_{phase}")
    os.makedirs(dossier, exist_ok=True)

    lr, hr, noms = charger_split(split, phase)
    hr_float = hr.astype(np.float32) / 127.5 - 1.0
    print(f"Évaluation sur {len(lr)} images du split '{split}'")

    lignes, couts, predictions = [], [], {}
    for methode in methodes:
        if methode != "bicubique" and not os.path.exists(chemin_poids(methode, phase)):
            print(f"- {methode} : poids introuvables ({chemin_poids(methode, phase)}), ignorée")
            continue
        print(f"- {methode}...")
        sr = predire(construire_methode(methode, phase), lr)
        valeurs_psnr = psnr(hr_float, sr).numpy()
        valeurs_ssim = ssim(hr_float, sr).numpy()
        valeurs_lpips = calculer_lpips(sr, hr_float)
        for i in range(len(lr)):
            lignes.append({"methode": methode, "indice": i, "image": noms[i],
                           "psnr": valeurs_psnr[i], "ssim": valeurs_ssim[i], "lpips": valeurs_lpips[i]})
        couts.append({"methode": methode, **mesurer_cout(methode, phase)})
        predictions[methode] = vers_uint8(sr)

    par_image = pd.DataFrame(lignes)
    par_image.to_csv(os.path.join(dossier, "metriques_par_image.csv"), index=False)

    # Tableau récapitulatif : moyenne ± écart-type, puis le coût de chaque méthode
    resume = par_image.groupby("methode", sort=False)[["psnr", "ssim", "lpips"]].agg(["mean", "std"])
    resume.columns = [f"{m}_{s}" for m, s in resume.columns]
    tableau = resume.reset_index().merge(pd.DataFrame(couts), on="methode")
    tableau.to_csv(os.path.join(dossier, "tableau.csv"), index=False)

    np.savez_compressed(os.path.join(dossier, "predictions.npz"), lr=lr, hr=hr, noms=noms, **predictions)
    print(tableau.round(4).to_string(index=False))
    return tableau


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation PSNR / SSIM / LPIPS et coût.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--phase", default="test", choices=list(config.SUBSETS))
    parser.add_argument("--methodes", nargs="+", default=METHODES, choices=METHODES)
    args = parser.parse_args()
    evaluer(args.split, args.phase, args.methodes)
