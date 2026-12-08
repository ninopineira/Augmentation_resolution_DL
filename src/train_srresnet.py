"""Pré-entraîne le générateur SRResNet avec la MSE (étape 1 de SRGAN, et référence à part entière).

    python -m src.train_srresnet --phase test
    python -m src.train_srresnet --phase final
"""
import argparse

import config
from src.entrainement_mse import entrainer_mse
from src.models.srresnet import construire_srresnet

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement de SRResNet (MSE).")
    parser.add_argument("--phase", default="test", choices=list(config.SUBSETS))
    parser.add_argument("--epochs", type=int, default=config.EPOCHS["srresnet"])
    parser.add_argument("--recommencer", action="store_true",
                        help="ignore et efface les checkpoints existants")
    args = parser.parse_args()

    config.set_seeds()
    config.configurer_gpu()
    entrainer_mse(construire_srresnet(), "srresnet", args.phase, args.epochs, args.recommencer)
