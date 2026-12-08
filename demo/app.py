"""Démo Gradio : une photo -> réduite en 32x32 -> bicubique / SRResNet / SRGAN, à côté de l'original.

    python demo/app.py --phase final --cpu            # en local, sur CPU
    python demo/app.py --phase final --cpu --share    # depuis Colab (lien public temporaire)

On peut charger sa propre photo ou choisir un visage du jeu de test.
Attention : les modèles ont appris sur des visages CelebA alignés et recadrés ; une photo
mal cadrée ou un visage de profil donnera de moins bons résultats (c'est une limite à montrer).
"""
import argparse
import os
import sys

# Rendre `config` et `src` importables quand on lance `python demo/app.py` depuis la racine.
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)


def preparer_photo(image):
    """Photo quelconque (PIL) -> (LR 32x32, HR 128x128) en uint8, comme pour CelebA."""
    import numpy as np
    from PIL import Image

    import config
    image = image.convert("RGB")
    largeur, hauteur = image.size
    cote = min(largeur, hauteur)
    gauche, haut = (largeur - cote) // 2, (hauteur - cote) // 2
    image = image.crop((gauche, haut, gauche + cote, haut + cote))
    hr = image.resize((config.HR_SIZE, config.HR_SIZE), Image.BICUBIC)
    lr = hr.resize((config.LR_SIZE, config.LR_SIZE), Image.BICUBIC)
    return np.array(lr), np.array(hr)


def lancer(phase, partager):
    import gradio as gr
    import numpy as np
    from PIL import Image

    import config
    from src.data import charger_split
    from src.evaluate import chemin_poids, construire_methode, predire
    from src.visualize import agrandir_pixels

    # Chargement des modèles une seule fois au démarrage
    modeles = {"Bicubique": None}
    for nom, methode in [("SRResNet (MSE)", "srresnet"), ("SRGAN", "srgan")]:
        if os.path.exists(chemin_poids(methode, phase)):
            modeles[nom] = construire_methode(methode, phase)
        else:
            print(f"Poids de {methode} introuvables, méthode absente de la démo")

    # Quelques exemples du jeu de test, sauvés en PNG pour Gradio
    dossier_exemples = os.path.join(config.RESULTS_DIR, "demo_exemples")
    os.makedirs(dossier_exemples, exist_ok=True)
    exemples = []
    try:
        _, hr_test, _ = charger_split("test", phase)
        for i in range(8):
            chemin = os.path.join(dossier_exemples, f"test_{i}.png")
            Image.fromarray(hr_test[i]).save(chemin)
            exemples.append([chemin])
    except FileNotFoundError:
        print("Jeu de test introuvable : pas d'exemples dans la démo")

    def super_resoudre(image):
        lr, hr = preparer_photo(image)
        sorties = [agrandir_pixels(lr)]
        for modele in modeles.values():
            sr = predire(modele, lr[None])[0]
            sorties.append(np.clip((sr + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8))
        sorties.append(hr)
        return sorties

    with gr.Blocks(title="Super-résolution de visages x4") as demo:
        gr.Markdown("## Super-résolution de visages x4 (32x32 → 128x128) : bicubique, SRResNet, SRGAN")
        with gr.Row():
            entree = gr.Image(type="pil", label="Photo d'entrée (visage centré)")
            bouton = gr.Button("Super-résoudre", variant="primary")
        noms = ["Entrée LR 32x32 (pixels agrandis)"] + list(modeles) + ["Original 128x128"]
        with gr.Row():
            sorties = [gr.Image(label=nom, height=256) for nom in noms]
        if exemples:
            gr.Examples(exemples, inputs=entree)
        bouton.click(super_resoudre, inputs=entree, outputs=sorties)

    demo.launch(share=partager)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Démo Gradio de super-résolution.")
    parser.add_argument("--phase", default="final", choices=["test", "final"])
    parser.add_argument("--cpu", action="store_true", help="force l'inférence sur CPU")
    parser.add_argument("--share", action="store_true", help="crée un lien public (Colab)")
    args = parser.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # à faire avant d'importer TensorFlow
    lancer(args.phase, args.share)
