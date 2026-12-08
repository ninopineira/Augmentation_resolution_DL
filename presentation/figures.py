"""Figures du deck « Architectures de super-résolution » (PNG 200 dpi, style my-pptx).

Lancer depuis la racine du projet :
    python presentation/figures.py
Toutes les valeurs viennent des fichiers de results/ et data/ (phase test, 500 images).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RACINE = Path(__file__).resolve().parents[1]
RES = RACINE / "results"
SORTIE = Path(__file__).resolve().parent / "figures"
SORTIE.mkdir(exist_ok=True)

BLEU, ROUGE, GRIS, GRIS_TXT = "#006EEF", "#FF0909", "#8A8F98", "#5F6368"

mpl.rcParams.update({
    "font.family": ["Open Sans", "Segoe UI", "Arial", "DejaVu Sans"], "font.size": 14,
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
    "xtick.color": "#000000", "ytick.color": "#000000",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E4DD",
    "axes.prop_cycle": mpl.cycler(color=[BLEU, ROUGE, GRIS, "#5FA8A8", "#C9A227"]),
    "lines.linewidth": 2.5, "savefig.dpi": 200, "figure.constrained_layout.use": True,
    "axes.formatter.use_locale": False,
})


def virgule(x, dec=1):
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{dec}f}".replace(".", ",")


def sauver(fig, nom):
    fig.savefig(SORTIE / nom, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Slide 3 : LR / bicubique / HR d'une image du jeu de test
# --------------------------------------------------------------------------
def fig_lr_hr(idx=44):
    d = np.load(RACINE / "data" / "test.npz", allow_pickle=False)
    lr, hr = d["lr"][idx], d["hr"][idx]
    bic = np.asarray(Image.fromarray(lr).resize((128, 128), Image.BICUBIC))
    fig, axes = plt.subplots(1, 3, figsize=(12.13, 4.2))
    legendes = ["Entrée LR : 32×32 pixels", "Bicubique ×4 : 128×128", "Cible HR : 128×128"]
    for ax, img, leg in zip(axes, [lr, bic, hr], legendes):
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(leg, fontsize=16)
    sauver(fig, "f03_lr_hr.png")


# --------------------------------------------------------------------------
# Slide 7 : noyau de l'interpolation bicubique (Keys, a = -0,5)
# --------------------------------------------------------------------------
def fig_noyau_cubique(a=-0.5):
    x = np.linspace(-2.2, 2.2, 600)
    ax_ = np.abs(x)
    w = np.where(ax_ <= 1, (a + 2) * ax_**3 - (a + 3) * ax_**2 + 1,
                 np.where(ax_ < 2, a * ax_**3 - 5 * a * ax_**2 + 8 * a * ax_ - 4 * a, 0))
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    ax.plot(x, w, color=BLEU)
    ax.axhline(0, color="#000000", lw=1)
    xs = np.array([-1.5, -0.5, 0.5, 1.5])  # distances des 4 voisins pour un point à mi-chemin
    ws = np.interp(xs, x, w)
    ax.plot(xs, ws, "o", color=ROUGE, ms=9)
    ax.set_xlabel("distance au pixel LR voisin (en pixels LR)")
    ax.set_ylabel("poids du voisin")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: virgule(v, 1)))
    sauver(fig, "f07_noyau_cubique.png")


# --------------------------------------------------------------------------
# Slide 15 : principe du pixel shuffle (4 canaux 2×2 -> 1 canal 4×4)
# --------------------------------------------------------------------------
def fig_pixel_shuffle():
    couleurs = [BLEU, ROUGE, GRIS, "#C9A227"]
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    ax.set_xlim(0, 14), ax.set_ylim(0, 8.3), ax.set_aspect("equal"), ax.axis("off")
    # 4 canaux 2x2, disposés en carré et séparés
    for c in range(4):
        x0, y0 = 0.4 + (c % 2) * 2.6, 4.6 - (c // 2) * 2.9
        ax.text(x0 + 1, y0 + 2.25, f"canal {c + 1}", ha="center", fontsize=14, color=GRIS_TXT)
        for i in range(2):
            for j in range(2):
                ax.add_patch(plt.Rectangle((x0 + j, y0 + 1 - i), 1, 1, fc=couleurs[c],
                                           ec="#FFFFFF", lw=2))
                ax.text(x0 + j + 0.5, y0 + 1.5 - i, f"{i * 2 + j + 1}", ha="center",
                        va="center", color="#FFFFFF", fontsize=14)
    ax.text(2.7, 0.5, "4 canaux de 2×2", ha="center", fontsize=16)
    ax.annotate("", xy=(7.6, 4.2), xytext=(5.4, 4.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#000000"))
    ax.text(6.5, 4.6, "réorganisation", ha="center", fontsize=14, color=GRIS_TXT)
    # 1 canal 4x4 : le pixel (i, j) du canal c va en (2i + c//2, 2j + c%2)
    x0, y0 = 8.4, 2.2
    for c in range(4):
        for i in range(2):
            for j in range(2):
                ligne, col = 2 * i + c // 2, 2 * j + c % 2
                ax.add_patch(plt.Rectangle((x0 + col, y0 + 3 - ligne), 1, 1, fc=couleurs[c],
                                           ec="#FFFFFF", lw=2))
                ax.text(x0 + col + 0.5, y0 + 3.5 - ligne, f"{i * 2 + j + 1}", ha="center",
                        va="center", color="#FFFFFF", fontsize=14)
    ax.text(10.4, 0.5, "1 canal de 4×4", ha="center", fontsize=16)
    sauver(fig, "f15_pixel_shuffle.png")


# --------------------------------------------------------------------------
# Résultats (phase test)
# --------------------------------------------------------------------------
NOMS = {"bicubique": "Bicubique", "srcnn": "SRCNN", "srresnet": "SRResNet", "srgan": "SRGAN"}


def fig_perception_distorsion():
    t = pd.read_csv(RES / "evaluation_test_test" / "tableau.csv")
    couleurs = {"bicubique": GRIS, "srcnn": GRIS, "srresnet": BLEU, "srgan": ROUGE}
    decal = {"bicubique": (0.08, 0.0), "srcnn": (0.08, 0.0), "srresnet": (-0.12, 0.016),
             "srgan": (0.08, 0.0)}
    fig, ax = plt.subplots(figsize=(12.13, 4.2))
    for _, r in t.iterrows():
        m = r["methode"]
        ax.plot(r["psnr_mean"], r["lpips_mean"], "o", ms=13, color=couleurs[m])
        dx, dy = decal[m]
        ax.text(r["psnr_mean"] + dx, r["lpips_mean"] + dy,
                f"{NOMS[m]}  ({virgule(r['psnr_mean'], 2)} dB ; {virgule(r['lpips_mean'], 3)})",
                va="center", ha="right" if dx < 0 else "left", fontsize=15, color=couleurs[m]
                if m in ("srresnet", "srgan") else GRIS_TXT)
    ax.set_xlabel("PSNR moyen (dB), plus haut = plus fidèle aux pixels")
    ax.set_ylabel("LPIPS moyen, plus bas = meilleur")
    ax.set_xlim(24.4, 29.6), ax.set_ylim(0, 0.36)
    ax.grid(True, axis="both")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: virgule(v, 1)))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: virgule(v, 2)))
    sauver(fig, "f28_perception_distorsion.png")


def recadrer_grille(source, lignes, nom):
    """Garde l'en-tête et quelques lignes d'une grille comparative existante."""
    img = Image.open(RES / "figures_finales" / source).convert("RGB")
    a = np.asarray(img)
    # Lignes d'images détectées dans la figure d'origine (1965x2129 px)
    bornes = [(61, 367), (405, 711), (750, 1055), (1094, 1400), (1439, 1744), (1783, 2089)]
    from PIL import ImageDraw, ImageFont
    entete = Image.new("RGB", (a.shape[1], 48), "white")
    dessin = ImageDraw.Draw(entete)
    police = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 30)
    titres = ["LR 32×32", "Bicubique", "SRCNN", "SRResNet", "SRGAN", "HR (cible)"]
    for k, t in enumerate(titres):  # centres des 6 colonnes de la figure d'origine
        dessin.text((167 + k * 326.3, 26), t, fill="black", font=police, anchor="mm")
    morceaux = [np.asarray(entete)]
    for k in lignes:
        y0, y1 = bornes[k]
        morceaux.append(a[y0 - 2:y1 + 36])
    Image.fromarray(np.concatenate(morceaux)).save(SORTIE / nom)


def fig_courbes_mse():
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    for nom, couleur in [("srcnn", GRIS), ("srresnet", BLEU)]:
        h = pd.read_csv(RES / f"{nom}_test" / "historique.csv")
        ep = h["epoch"] + 1
        ax.plot(ep, h["psnr"], color=couleur, lw=2.5)
        ax.plot(ep, h["val_psnr"], color=couleur, lw=1.8, ls="--")
        if nom == "srresnet":
            ax.text(ep.iloc[-1] + 0.6, h["val_psnr"].iloc[-1], NOMS[nom], color=couleur,
                    va="center", fontsize=15)
        else:
            ax.text(7, 27.4, NOMS[nom], color=GRIS_TXT, va="center", fontsize=15)
    ax.set_xlabel("époque")
    ax.set_ylabel("PSNR (dB)")
    ax.set_ylim(20, 28.5), ax.set_xlim(0, 47)
    ax.text(25, 21.2, "trait plein : entraînement · tirets : validation", fontsize=14,
            color=GRIS_TXT, ha="center")
    sauver(fig, "f31_courbes_mse.png")


def fig_srgan_dynamique():
    h = pd.read_csv(RES / "srgan_test" / "historique.csv")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.1, 4.2), sharex=True)
    a1.plot(h["epoch"], h["precision_d"] * 100, color=BLEU)
    a1.set_ylabel("précision D (%)")
    a1.set_ylim(80, 100)
    a2.plot(h["epoch"], h["val_psnr"], color=ROUGE)
    a2.set_ylabel("PSNR val. (dB)")
    a2.set_ylim(22.5, 26)
    a2.set_xlabel("époque de SRGAN")
    a2.axvline(8, color=GRIS, lw=1.2, ls="--")
    a2.text(8.2, 25.5, "learning rate ÷ 10", fontsize=14, color=GRIS_TXT)
    sauver(fig, "f32_srgan_dynamique.png")


def fig_sous_groupes():
    t = pd.read_csv(RES / "figures_finales" / "metriques_sous_groupes.csv")
    methodes = ["bicubique", "srcnn", "srresnet", "srgan"]
    ecarts, effectifs = {}, {}
    for attr in ["Wearing_Hat", "Eyeglasses"]:
        sous = t[t["attribut"] == attr]
        avec = sous[sous["present"]].set_index("methode")
        sans = sous[~sous["present"]].set_index("methode")
        ecarts[attr] = [avec.loc[m, "psnr"] - sans.loc[m, "psnr"] for m in methodes]
        effectifs[attr] = int(avec["n_images"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    x = np.arange(len(methodes))
    l = 0.38
    b1 = ax.bar(x - l / 2, ecarts["Wearing_Hat"], l, color=BLEU)
    b2 = ax.bar(x + l / 2, ecarts["Eyeglasses"], l, color=GRIS)
    for barres in (b1, b2):
        for b in barres:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v - 0.04, virgule(v, 2), ha="center",
                    va="top", fontsize=14)
    ax.axhline(0, color="#000000", lw=1)
    ax.set_xticks(x, [NOMS[m] for m in methodes])
    ax.set_ylabel("écart de PSNR (dB)")
    ax.set_ylim(-1.55, 0.35)
    ax.grid(False)
    ax.text(3.45, 0.18, f"chapeau ({effectifs['Wearing_Hat']} images)", color=BLEU,
            ha="right", fontsize=14)
    ax.text(-0.45, 0.18, f"lunettes ({effectifs['Eyeglasses']} images)", color=GRIS_TXT,
            fontsize=14)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: virgule(v, 1)))
    sauver(fig, "f35_sous_groupes.png")


# --------------------------------------------------------------------------
# Équations (mathtext, PNG transparent 300 dpi), avec des morceaux colorés
# --------------------------------------------------------------------------
def equation(morceaux, nom, taille=30):
    """`morceaux` : liste de (texte mathtext, couleur) posés bout à bout."""
    fig = plt.figure(figsize=(12, 1.2))
    fig.set_constrained_layout(False)
    rendu = fig.canvas.get_renderer()
    x = 0.0
    for txt, coul in morceaux:
        t = fig.text(x, 0.5, txt, fontsize=taille, color=coul, va="center", ha="left",
                     math_fontfamily="cm")
        larg = t.get_window_extent(renderer=rendu).width / fig.bbox.width
        x += larg + 0.004
    fig.savefig(SORTIE / nom, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def equations():
    N = "#000000"
    equation([(r"$\mathcal{L}_{MSE} = \frac{1}{N}\sum_{i=1}^{N}"
               r"\left(\hat{y}_i - y_i\right)^2$", N)], "eq_mse.png")
    equation([(r"$\mathcal{L}_D = -\log\,\sigma\!\left(D(I^{HR})\right)$", N),
              (r"$-\,\log\left(1-\sigma\!\left(D(G(I^{LR}))\right)\right)$", N)], "eq_d.png")
    equation([(r"$\mathcal{L}_G = \mathrm{MSE}\left(\frac{\phi(I^{HR})}{12{,}75},"
               r"\frac{\phi(G(I^{LR}))}{12{,}75}\right)$", N),
              (r"$+$", N),
              (r"$10^{-3}$", ROUGE),
              (r"$\cdot\left(-\log\,\sigma\!\left(D(G(I^{LR}))\right)\right)$", N)], "eq_g.png")


if __name__ == "__main__":
    fig_lr_hr()
    fig_noyau_cubique()
    fig_pixel_shuffle()
    fig_perception_distorsion()
    recadrer_grille("grille_comparative.png", [1, 3], "f29_grille.png")
    recadrer_grille("cas_echec.png", [1, 3], "f34_cas_echec.png")
    fig_courbes_mse()
    fig_srgan_dynamique()
    fig_sous_groupes()
    equations()
    print("Figures écrites dans", SORTIE)


# --------------------------------------------------------------------------
# Découpage des grilles existantes en vignettes (les légendes d'origine sont
# trop petites une fois réduites : on les remet en texte natif dans le deck)
# --------------------------------------------------------------------------
def _segments(masque):
    """Débuts et fins des suites de True dans un vecteur booléen."""
    segs, debut = [], None
    for i, v in enumerate(masque):
        if v and debut is None:
            debut = i
        if not v and debut is not None:
            segs.append((debut, i))
            debut = None
    if debut is not None:
        segs.append((debut, len(masque)))
    return segs


def vignettes(source, prefixe, bandes=None):
    """Enregistre chaque image encadrée d'une figure existante.

    Les cadres sont repérés sur la ligne de bordure supérieure de chaque bande :
    on y cherche les longues suites de pixels sombres (une par image).
    """
    a = np.asarray(Image.open(RES / "figures_finales" / source).convert("RGB"))
    sombre = a.mean(axis=2) < 80
    if bandes is None:
        bords = _segments(sombre.mean(axis=1) > 0.5)
        bandes = [(bords[i][0], bords[i + 1][1]) for i in range(0, len(bords) - 1, 2)]
    for r, (y0, y1) in enumerate(bandes):
        cadres = [c for c in _segments(sombre[y0]) if c[1] - c[0] > 100]
        for c, (x0, x1) in enumerate(cadres):
            Image.fromarray(a[y0 + 3:y1 - 3, x0 + 3:x1 - 3]).save(SORTIE / f"{prefixe}_{r}_{c}.png")
    print(source, len(bandes), "lignes,", len(cadres), "colonnes")

if __name__ == "__main__":
    BANDES = [(61, 367), (405, 711), (750, 1055), (1094, 1400), (1439, 1744), (1783, 2089)]
    vignettes("grille_comparative.png", "t_grille", BANDES)
    vignettes("cas_echec.png", "t_echec", BANDES)
    vignettes("zooms_44.png", "t_zoom", [(42, 200), (243, 401)])
