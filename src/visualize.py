"""Figures pour la présentation : aperçus, grilles comparatives, zooms, courbes, cas d'échec.

Toutes les fonctions prennent des images uint8 (0-255) ou float dans [-1, 1] et les
convertissent avec `vers_uint8`.
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import config


def vers_uint8(image):
    """Convertit une image (ou un batch) float dans [-1, 1] en uint8 ; laisse l'uint8 tel quel."""
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    return np.clip((image + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)


def agrandir_pixels(lr, taille=config.HR_SIZE):
    """Agrandit l'image LR sans interpolation (plus proche voisin) pour bien voir ses pixels."""
    return np.array(Image.fromarray(lr).resize((taille, taille), Image.NEAREST))


def afficher_ou_sauver(fig, chemin=None):
    """Sauve la figure en PNG si `chemin` est donné, sinon l'affiche (dans un notebook)."""
    fig.tight_layout()
    if chemin:
        fig.savefig(chemin, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def sauver_apercu(lr, sr, hr, chemin):
    """Une ligne par image : LR agrandie | SR | HR, collées côte à côte dans un PNG."""
    lignes = []
    for i in range(len(lr)):
        lignes.append(np.concatenate([agrandir_pixels(lr[i]), vers_uint8(sr[i]), hr[i]], axis=1))
    Image.fromarray(np.concatenate(lignes, axis=0)).save(chemin)


def grille_comparative(lr, hr, predictions, indices, chemin=None, metriques=None):
    """Grille : une ligne par visage, colonnes LR / méthodes / HR.

    predictions : dict {nom_méthode: tableau uint8 (N, 128, 128, 3)}
    metriques   : dict optionnel {nom_méthode: {"psnr": tableau, "lpips": tableau}}
                  pour écrire PSNR / LPIPS sous chaque image.
    """
    colonnes = ["LR (32x32)"] + list(predictions) + ["HR (original)"]
    fig, axes = plt.subplots(len(indices), len(colonnes),
                             figsize=(2.2 * len(colonnes), 2.4 * len(indices)), squeeze=False)
    for ligne, idx in enumerate(indices):
        images = [agrandir_pixels(lr[idx])] + [p[idx] for p in predictions.values()] + [hr[idx]]
        for col, (titre, image) in enumerate(zip(colonnes, images)):
            ax = axes[ligne, col]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if ligne == 0:
                ax.set_title(titre, fontsize=10)
            nom = colonnes[col]
            if metriques and nom in metriques:
                m = metriques[nom]
                ax.set_xlabel(f"{m['psnr'][idx]:.1f} dB / {m['lpips'][idx]:.3f}", fontsize=8)
    if metriques:
        fig.suptitle("Sous chaque image : PSNR (dB, plus haut = mieux) / LPIPS (plus bas = mieux)",
                     fontsize=9)
    afficher_ou_sauver(fig, chemin)


def figure_zooms(hr, predictions, idx, chemin=None, boites=config.ZOOM_BOXES):
    """Pour un visage : une ligne par zone de zoom (yeux, cheveux), une colonne par méthode."""
    colonnes = list(predictions) + ["HR (original)"]
    images = list(predictions.values()) + [hr]
    fig, axes = plt.subplots(len(boites), len(colonnes),
                             figsize=(2.6 * len(colonnes), 1.6 * len(boites)), squeeze=False)
    for ligne, (zone, (x0, y0, x1, y1)) in enumerate(boites.items()):
        for col, (titre, tableau) in enumerate(zip(colonnes, images)):
            ax = axes[ligne, col]
            ax.imshow(tableau[idx][y0:y1, x0:x1], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if ligne == 0:
                ax.set_title(titre, fontsize=10)
            if col == 0:
                ax.set_ylabel(zone)
    afficher_ou_sauver(fig, chemin)


def lire_historique(chemin):
    """Lit un historique CSV (Keras ou SRGAN) en dict {colonne: liste de floats}."""
    with open(chemin) as f:
        lignes = list(csv.DictReader(f))
    if not lignes:
        raise RuntimeError(f"{chemin} est vide : aucune époque n'a été terminée. "
                           "Regarder la sortie de la cellule d'entraînement (erreur ou interruption).")
    return {cle: [float(l[cle]) for l in lignes] for cle in lignes[0]}


def courbes_apprentissage(phase, chemin=None):
    """Courbes : perte MSE et PSNR val (SRCNN, SRResNet), pertes G et D et PSNR val (SRGAN)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for nom in ["srcnn", "srresnet"]:
        fichier = os.path.join(config.RESULTS_DIR, f"{nom}_{phase}", "historique.csv")
        if os.path.exists(fichier):
            h = lire_historique(fichier)
            epoques = [e + 1 for e in h["epoch"]]  # Keras numérote à partir de 0
            axes[0].plot(epoques, h["loss"], label=f"{nom} (train)")
            axes[0].plot(epoques, h["val_loss"], "--", label=f"{nom} (val)")
            axes[2].plot(epoques, h["val_psnr"], label=nom)

    fichier = os.path.join(config.RESULTS_DIR, f"srgan_{phase}", "historique.csv")
    if os.path.exists(fichier):
        h = lire_historique(fichier)
        axes[1].plot(h["epoch"], h["perte_g"], label="G (contenu + adv)")
        axes[1].plot(h["epoch"], h["perte_d"], label="D")
        axes[1].plot(h["epoch"], h["perte_contenu"], "--", label="G : contenu VGG")
        axes[2].plot(h["epoch"], h["val_psnr"], label="srgan")

    axes[0].set_title("Perte MSE")
    axes[0].set_yscale("log")
    axes[1].set_title("SRGAN : pertes du générateur et du discriminateur")
    axes[2].set_title("PSNR sur la validation (dB)")
    for ax in axes:
        ax.set_xlabel("époque")
        ax.legend()
        ax.grid(alpha=0.3)
    afficher_ou_sauver(fig, chemin)


def preparer_evaluation_humaine(sr_a, sr_b, nom_a, nom_b, n, dossier, seed=config.SEED):
    """Bonus : prépare n paires d'images (méthode A vs B) en ordre aléatoire pour un test en aveugle.

    Chaque paire est un PNG « gauche | droite ». La clé (quelle méthode est à gauche)
    est écrite dans cle.csv, à ne pas montrer aux participants.
    """
    os.makedirs(dossier, exist_ok=True)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(sr_a), size=n, replace=False)
    with open(os.path.join(dossier, "cle.csv"), "w", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["paire", "indice_test", "gauche", "droite"])
        for k, idx in enumerate(indices):
            a_gauche = rng.random() < 0.5
            gauche, droite = (sr_a[idx], sr_b[idx]) if a_gauche else (sr_b[idx], sr_a[idx])
            separation = np.full((config.HR_SIZE, 8, 3), 255, dtype=np.uint8)
            paire = np.concatenate([gauche, separation, droite], axis=1)
            Image.fromarray(paire).resize((paire.shape[1] * 2, paire.shape[0] * 2),
                                          Image.NEAREST).save(os.path.join(dossier, f"paire_{k:02d}.png"))
            ecrivain.writerow([k, int(idx), nom_a if a_gauche else nom_b, nom_b if a_gauche else nom_a])
