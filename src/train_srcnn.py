"""Entraîne SRCNN avec la MSE.

    python -m src.train_srcnn --phase test           # essai rapide (5 000 images)
    python -m src.train_srcnn --phase final          # run de la présentation
    python -m src.train_srcnn --phase final --recommencer   # efface le run précédent
"""
import argparse

import config
from src.entrainement_mse import entrainer_mse
from src.models.srcnn import construire_srcnn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement de SRCNN (MSE).")
    parser.add_argument("--phase", default="test", choices=list(config.SUBSETS))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS["srcnn"])
    parser.add_argument("--recommencer", action="store_true",
                        help="ignore et efface les checkpoints existants")
    args = parser.parse_args()

    config.set_seeds()
    config.configurer_gpu()
    # jit_compile=False : XLA ne gère pas l'agrandissement bicubique (ResizeBicubic) de SRCNN.
    entrainer_mse(construire_srcnn(), "srcnn", args.phase, args.epochs, args.recommencer,
                  jit_compile=False)
