"""Deck « Architectures de super-résolution » (style my-pptx).

Lancer depuis presentation/ après figures.py :
    python build_deck.py
"""
import math
import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SKILL = Path(r"C:/Users/ninop/.claude/skills/my-pptx")
LOGO = SKILL / "assets" / "logo_ecole.png"
ICI = Path(__file__).resolve().parent
FIG = ICI / "figures"
SORTIE = ICI / "2026-11-25_architectures-sr_v1.pptx"

W, H, MARGE = 13.333, 7.5, 0.6
UTILE = W - 2 * MARGE
C = {"fond": "FFFFFF", "texte": "000000", "gris": "5F6368", "accent": "006EEF",
     "alerte": "FF0909", "ligne": "E6E4DD", "bloc": "F0EEE8", "blanc": "FFFFFF"}
# Open Sans n'est pas installée sur ce poste : police de secours Segoe UI (§3.2).
P = {"texte": "Segoe UI", "mono": "Cambria"}


def couleur(nom):
    return RGBColor.from_string(C[nom])


def nouveau_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    return prs


def nouvelle_slide(prs, fond="fond"):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = couleur(fond)
    return s


def _run(par, contenu, taille, teinte, police, gras):
    run = par.add_run()
    if police == "texte":
        contenu = re.sub(r" ([:;?!»])", "\u00a0\\1", contenu).replace("« ", "«\u00a0")
    run.text = contenu
    run.font.name, run.font.size, run.font.bold = P[police], Pt(taille), gras
    run.font.color.rgb = couleur(teinte)
    return run


def texte(s, contenu, x, y, w, h, taille=20, teinte="texte", police="texte",
          gras=False, droite=False, interligne=None, centre=False, milieu=False):
    zone = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = zone.text_frame
    tf.word_wrap, tf.auto_size = True, MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if milieu:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.RIGHT if droite else (PP_ALIGN.CENTER if centre else PP_ALIGN.LEFT)
    if interligne:
        par.line_spacing = interligne
    _run(par, contenu, taille, teinte, police, gras)
    return zone


def entete(s, surtitre, titre):
    texte(s, surtitre.upper(), MARGE, 0.5, 9.0, 0.3, 12, "accent", gras=True)
    taille = 32 if len(titre) <= 46 else 30
    texte(s, titre, MARGE, 0.8, 10.5, 1.0, taille, gras=True, interligne=1.1)


def pied(s, prs, auteur="Nino PINEIRA"):
    """En bas à gauche : logo puis nom ; en bas à droite : numéro."""
    x = MARGE
    if LOGO.exists():
        img = s.shapes.add_picture(str(LOGO), Inches(x), Inches(6.9), height=Inches(0.35))
        x += img.width / 914400 + 0.2
    texte(s, auteur, x, 6.95, 6.0, 0.3, 10, "gris")
    numero = str(prs.slides.index(s) + 1)
    texte(s, numero, W - MARGE - 1.0, 6.95, 1.0, 0.3, 10, "gris", police="mono", droite=True)


def notes(s, discours):
    s.notes_slide.notes_text_frame.text = discours


# --------------------------------------------------------------------------
# Briques communes
# --------------------------------------------------------------------------
def contenu(prs, surtitre, titre, discours):
    s = nouvelle_slide(prs)
    entete(s, surtitre, titre)
    pied(s, prs)
    notes(s, discours)
    return s


def puces(s, items, x=MARGE, y=2.0, w=7.1, h=4.4, taille=20):
    zone = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = zone.text_frame
    tf.word_wrap, tf.auto_size = True, MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for k, item in enumerate(items):
        par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        par.line_spacing = 1.25
        par.space_after = Pt(14)
        _run(par, "– " + item, taille, "texte", "texte", False)
    return zone


def image(s, chemin, x, y, w=None, h=None):
    """Insère une image dans la boîte (x, y, w, h) sans la déformer, calée en haut à gauche."""
    larg, haut = Image.open(chemin).size
    if w and h:
        if larg / haut > w / h:
            h = w * haut / larg
        else:
            w = h * larg / haut
    elif w:
        h = w * haut / larg
    else:
        w = h * larg / haut
    s.shapes.add_picture(str(chemin), Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def legende(s, contenu_, x, y, w=UTILE):
    texte(s, contenu_, x, y, w, 0.3, 12, "gris")


def rect(s, x, y, w, h, fond="bloc", lignes=(), centre=True):
    """Rectangle sans contour ; `lignes` = [(texte, taille, teinte, police, gras), ...]."""
    forme = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forme.fill.solid()
    forme.fill.fore_color.rgb = couleur(fond)
    forme.line.fill.background()
    forme.shadow.inherit = False
    tf = forme.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k, (t, taille, teinte, police, gras) in enumerate(lignes):
        par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        par.alignment = PP_ALIGN.CENTER if centre else PP_ALIGN.LEFT
        _run(par, t, taille, teinte, police, gras)
    return forme


def cercle(s, x, y, d, fond, contenu_, taille=20, teinte="blanc"):
    forme = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    forme.fill.solid()
    forme.fill.fore_color.rgb = couleur(fond)
    forme.line.fill.background()
    forme.shadow.inherit = False
    tf = forme.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.CENTER
    _run(par, contenu_, taille, teinte, "texte", True)
    return forme


def trait(s, x1, y1, x2, y2, teinte="texte", epaisseur=1.5, pointe=True):
    """Segment (flèche si `pointe`) de 1,5 pt."""
    ligne = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    ligne.line.color.rgb = couleur(teinte)
    ligne.line.width = Pt(epaisseur)
    if pointe:
        ln = ligne.line._get_or_add_ln()
        fin = etree.SubElement(ln, qn("a:tailEnd"))
        fin.set("type", "triangle")
        fin.set("w", "med")
        fin.set("len", "med")
    return ligne


def filet(s, x, y, w, teinte="ligne"):
    trait(s, x, y, x + w, y, teinte, 1.0, pointe=False)


def tableau(s, lignes, largeurs, x=MARGE, y=2.1, h_ligne=0.55, numeriques=(), gras=(),
            rouges=()):
    """Tableau dessiné en zones de texte : en-tête 14 pt gras, filets sous l'en-tête et en bas.

    `numeriques` : indices de colonnes alignées à droite en Cambria ;
    `gras` / `rouges` : ensembles de (ligne, colonne) à mettre en gras / en rouge.
    """
    total = sum(largeurs)
    for i, ligne in enumerate(lignes):
        xc = x
        for j, valeur in enumerate(ligne):
            entete_ = i == 0
            num = j in numeriques and not entete_
            texte(s, valeur, xc + 0.1, y + i * h_ligne, largeurs[j] - 0.2, h_ligne,
                  14 if entete_ else 16, "alerte" if (i, j) in rouges else "texte",
                  "mono" if num else "texte", gras=entete_ or (i, j) in gras,
                  droite=j in numeriques, milieu=True)
            xc += largeurs[j]
        if i == 0:
            filet(s, x, y + h_ligne, total)
    filet(s, x, y + len(lignes) * h_ligne, total)


def architecture(s, blocs, entree, sortie, cout, accent):
    """Gabarit G20. `blocs` : [(nom, dimension, nb d'éléments du tenseur), ...]."""
    n = len(blocs)
    larg_txt, larg_bloc = 1.35, 1.4
    gap = (UTILE - 2 * larg_txt - n * larg_bloc) / (n + 1)
    tailles = [math.log(b[2]) for b in blocs]
    t_min, t_max = min(tailles), max(tailles)
    centre_y = 3.95
    texte(s, entree, MARGE, centre_y - 0.5, larg_txt, 1.0, 16, milieu=True)
    x = MARGE + larg_txt + gap
    trait(s, x - gap + 0.05, centre_y, x - 0.05, centre_y)
    for k, (nom, dim, _) in enumerate(blocs):
        h = 1.0 + 2.5 * (tailles[k] - t_min) / (t_max - t_min) if t_max > t_min else 2.0
        en_avant = k == accent
        rect(s, x, centre_y - h / 2, larg_bloc, h, "accent" if en_avant else "bloc",
             [(nom, 16, "blanc" if en_avant else "texte", "texte", True)])
        texte(s, dim, x - 0.1, centre_y + h / 2 + 0.08, larg_bloc + 0.2, 0.3, 14, "gris",
              "mono", centre=True)
        x += larg_bloc + gap
        trait(s, x - gap + 0.05, centre_y, x - 0.05, centre_y)
    texte(s, sortie, x, centre_y - 0.5, larg_txt, 1.0, 16, milieu=True)
    texte(s, cout, MARGE, 6.15, UTILE, 0.35, 16, "gris")


def grille_images(s, prefixe, lignes, entetes, legendes, cote, y=2.0, gap=0.17, hauteur=None):
    """Vignettes extraites par figures.py ; en-têtes et légendes en texte natif (14 pt)."""
    hauteur = hauteur or cote
    for j, t in enumerate(entetes):
        texte(s, t, MARGE + j * (cote + gap), y, cote, 0.3, 14, gras=True, centre=True)
    yl = y + 0.35
    for i, r in enumerate(lignes):
        for j in range(len(entetes)):
            s.shapes.add_picture(str(FIG / f"{prefixe}_{r}_{j}.png"), Inches(MARGE + j * (cote + gap)),
                                 Inches(yl), Inches(cote), Inches(hauteur))
            if legendes and legendes[i][j]:
                texte(s, legendes[i][j], MARGE + j * (cote + gap) - 0.1, yl + hauteur + 0.03,
                      cote + 0.2, 0.3, 14, "gris", "mono", centre=True)
        yl += hauteur + (0.4 if legendes else 0.15)
    return yl


def section(prs, numero, titre, discours):
    s = nouvelle_slide(prs, "accent")
    texte(s, numero, MARGE, 2.8, 2.0, 0.4, 20, "blanc", "mono")
    texte(s, titre, MARGE, 3.2, 11.0, 1.2, 44, "blanc", gras=True, interligne=1.1)
    notes(s, discours)
    return s


MOTS_CLES = re.compile(r"\b(def|with|as|for|in|return|if|else)\b")


def bloc_code(s, lignes, x, y, w, marquees=()):
    """Bloc de code (vrai code) en Cambria 14 pt ; barre rouge devant les lignes `marquees`."""
    pas = 17 / 72  # hauteur d'une ligne en pouces (interligne fixe de 17 pt)
    h = len(lignes) * pas + 0.4
    rect(s, x, y, w, h, "bloc")
    zone = s.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.2), Inches(w - 0.35),
                                Inches(h - 0.3))
    tf = zone.text_frame
    tf.word_wrap, tf.auto_size = False, MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for k, ligne in enumerate(lignes):
        par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        par.line_spacing = Pt(17)
        position = 0
        for m in MOTS_CLES.finditer(ligne):
            if m.start() > position:
                _run(par, ligne[position:m.start()], 14, "texte", "mono", False)
            _run(par, m.group(0), 14, "accent", "mono", False)
            position = m.end()
        if ligne.lstrip().startswith("#"):
            _run(par, ligne[position:], 14, "gris", "mono", False)
        elif position < len(ligne) or not ligne:
            _run(par, ligne[position:] or " ", 14, "texte", "mono", False)
    for k in marquees:
        barre = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.08),
                                   Inches(y + 0.2 + k * pas + 0.02), Pt(3), Inches(pas - 0.04))
        barre.fill.solid()
        barre.fill.fore_color.rgb = couleur("alerte")
        barre.line.fill.background()
    return lambda k: y + 0.2 + k * pas  # ordonnée de la ligne k


# --------------------------------------------------------------------------
# Construction des slides
# --------------------------------------------------------------------------
def construire():
    prs = nouveau_deck()

    # 1 · Couverture (G01)
    s = nouvelle_slide(prs)
    if LOGO.exists():
        s.shapes.add_picture(str(LOGO), Inches(MARGE), Inches(0.5), height=Inches(0.8))
    texte(s, "Super-résolution ×4 de visages : du bicubique à SRGAN", MARGE, 2.6, 10, 2.0,
          48, gras=True, interligne=1.1)
    texte(s, "Comment chaque réseau est construit, et ce qu'il donne sur CelebA", MARGE, 4.75,
          10, 0.5, 20, "gris")
    texte(s, "Nino PINEIRA — SOIA, ENSTA — 25 novembre 2026", MARGE, 6.2, 10, 0.4, 16)
    notes(s, "Ce deck me sert à comprendre les quatre méthodes du projet : bicubique, SRCNN, "
             "SRResNet et SRGAN. Pour chacune, je décris l'architecture couche par couche, puis "
             "je regarde les résultats obtenus en phase test sur CelebA.\n"
             "Transition : commençons par le problème lui-même.")

    # ---------------- 01 · Problème et données ----------------
    section(prs, "01", "Le problème et les données",
            "Avant les réseaux, je pose le problème et la façon dont les données sont fabriquées.\n"
            "Transition : voici à quoi ressemble une entrée et sa cible.")

    s = contenu(prs, "Le problème et les données",
                "Retrouver un visage 128×128 à partir de 32×32 pixels",
                "L'entrée du modèle est une image de 32 par 32 pixels, la cible est la même image "
                "en 128 par 128. Le bicubique agrandit sans rien inventer : l'image est floue. "
                "Tout l'enjeu est de récupérer les détails qui ont disparu : cils, mèches, texture "
                "de la peau.\nTransition : d'où viennent ces paires d'images ?")
    image(s, FIG / "f03_lr_hr.png", MARGE, 2.0, UTILE, 4.2)
    legende(s, "Image n° 44 du jeu de test CelebA. L'image LR est affichée en gros pixels "
               "pour montrer sa vraie résolution.", MARGE, 6.3)

    s = contenu(prs, "Le problème et les données",
                "Les paires LR/HR sont fabriquées à partir de CelebA",
                "On part des photos CelebA alignées et recadrées, en 178 par 218. On recadre au "
                "centre en carré, on réduit à 128 pour obtenir la cible HR, puis on réduit encore "
                "par 4 en bicubique pour obtenir l'entrée LR. La dégradation est donc connue et "
                "artificielle, ce qui sera une limite.\nTransition : pourquoi ce problème est "
                "difficile.")
    etapes = [("CelebA", "178×218"), ("Recadrage central", "178×178"),
              ("Réduction", "128×128 · HR"), ("Bicubique ÷ 4", "32×32 · LR"),
              ("Découpage", "5 000 / 500 / 500")]
    larg, gap = 2.07, 0.445
    for k, (nom, dim) in enumerate(etapes):
        x = MARGE + k * (larg + gap)
        rect(s, x, 3.3, larg, 1.3, "accent" if k == 3 else "bloc",
             [(nom, 16, "blanc" if k == 3 else "texte", "texte", True),
              (dim, 14, "blanc" if k == 3 else "gris", "mono", False)])
        if k < 4:
            trait(s, x + larg + 0.05, 3.95, x + larg + gap - 0.05, 3.95)
    legende(s, "Découpage en phase test : entraînement / validation / test. La phase finale "
               "prévoit 30 000 / 1 000 / 1 000 images (config.py).", MARGE, 5.0)

    s = contenu(prs, "Le problème et les données",
                "Le problème est mal posé : un pixel devient seize",
                "Chaque pixel LR résume un bloc de 4 par 4 pixels HR. Une infinité d'images HR "
                "différentes donnent exactement la même image LR. Il n'y a donc pas de solution "
                "unique : le réseau doit apprendre, à partir d'exemples, ce qui est plausible pour "
                "un visage.\nTransition : la méthode la plus simple, le bicubique.")
    puces(s, ["Un pixel LR résume un bloc de 4×4 pixels HR",
              "Une infinité d'images HR donnent la même image LR",
              "Le réseau apprend quelle solution est plausible pour un visage"])

    # ---------------- 02 · Bicubique ----------------
    section(prs, "02", "Bicubique",
            "Première méthode, sans apprentissage : c'est le plancher à battre.\n"
            "Transition : comment le bicubique calcule un pixel.")

    s = contenu(prs, "Bicubique",
                "Le bicubique interpole avec 16 voisins, sans apprentissage",
                "Pour chaque pixel HR, on prend les 4 par 4 pixels LR les plus proches et on fait "
                "une moyenne pondérée. Les poids viennent d'un noyau cubique fixe, tracé ici : "
                "les voisins proches comptent beaucoup, les plus lointains ont même un petit poids "
                "négatif, ce qui accentue un peu les bords. Rien n'est appris, donc aucune "
                "connaissance des visages.\nTransition : premier réseau, SRCNN.")
    puces(s, ["Pixel HR = moyenne pondérée de 4×4 pixels LR",
              "Poids donnés par un noyau cubique fixe",
              "Aucun paramètre appris : c'est le plancher à battre"], w=4.7)
    image(s, FIG / "f07_noyau_cubique.png", MARGE + 4.7 + 0.33, 2.0, 7.1, 4.2)
    legende(s, "Noyau de Keys (a = −0,5). Points rouges : poids des 4 voisins pour un pixel "
               "situé à mi-chemin.", MARGE + 5.03, 6.3, 7.1)

    # ---------------- 03 · SRCNN ----------------
    section(prs, "03", "SRCNN",
            "SRCNN, de Dong et al. en 2014, est le premier réseau de super-résolution : il est "
            "proche du CNN vu en TP.\nTransition : son architecture.")

    s = contenu(prs, "SRCNN", "SRCNN agrandit d'abord, puis corrige avec 3 convolutions",
                "SRCNN commence par agrandir l'image en bicubique, dans le modèle lui-même. Ensuite "
                "trois convolutions travaillent en pleine résolution 128 par 128 pour corriger le "
                "flou. Il n'y a ni pooling ni couche dense : le réseau est entièrement convolutif, "
                "donc il accepte n'importe quelle taille d'image.\nTransition : le rôle de chaque "
                "couche.")
    architecture(s, [("Bicubique ×4", "3×128×128", 3 * 128 * 128),
                     ("Conv 9×9 64 + ReLU", "64×128×128", 64 * 128 * 128),
                     ("Conv 1×1 32 + ReLU", "32×128×128", 32 * 128 * 128),
                     ("Conv 5×5 3", "3×128×128", 3 * 128 * 128)],
                 "Image LR 3×32×32", "Image HR 3×128×128",
                 "20 099 paramètres · 0,33 G MAC par image (multiplications-additions)", 0)

    s = contenu(prs, "SRCNN", "Chaque couche a un rôle : extraire, transformer, reconstruire",
                "La première couche, en 9 par 9, extrait des motifs locaux, comme un banc de "
                "filtres. La couche 1 par 1 transforme chaque vecteur de 64 motifs en 32 motifs de "
                "haute résolution : c'est une correspondance non linéaire, pixel par pixel. La "
                "dernière couche, linéaire, recombine ces motifs en 3 canaux RGB. Les trois quarts "
                "des paramètres sont dans la première couche.\nTransition : avec quelle perte on "
                "l'entraîne.")
    tableau(s, [["Couche", "Rôle", "Noyau", "Filtres", "Paramètres"],
                ["Conv 1 + ReLU", "Extraction de motifs", "9×9", "64", "15 616"],
                ["Conv 2 + ReLU", "Correspondance non linéaire", "1×1", "32", "2 080"],
                ["Conv 3", "Reconstruction", "5×5", "3", "2 403"],
                ["Total", "", "", "", "20 099"]],
            [2.4, 4.3, 1.5, 1.5, 2.4], numeriques={2, 3, 4}, gras={(4, 4)})
    legende(s, "Paramètres d'une convolution = noyau × noyau × canaux d'entrée × filtres + "
               "un biais par filtre (src/models/srcnn.py).", MARGE, 5.1)

    s = contenu(prs, "SRCNN", "SRCNN et SRResNet minimisent l'erreur quadratique pixel à pixel",
                "Les deux réseaux sans GAN sont entraînés avec la MSE : la moyenne des carrés des "
                "écarts entre pixels prédits et pixels cibles. Minimiser la MSE revient à "
                "maximiser le PSNR. Mais quand plusieurs images HR sont possibles, la MSE pousse "
                "vers leur moyenne, d'où des images lisses.\nTransition : SRResNet, un réseau "
                "beaucoup plus profond.")
    image(s, FIG / "eq_mse.png", MARGE, 2.3, h=1.0)
    texte(s, "ŷᵢ : valeur prédite du pixel i (dans [−1, 1])", MARGE, 4.0, 5.9, 0.4, 16)
    texte(s, "yᵢ : valeur du même pixel dans l'image HR", MARGE, 4.5, 5.9, 0.4, 16)
    texte(s, "N : nombre de pixels × canaux du batch", MARGE + 6.23, 4.0, 5.9, 0.4, 16)
    texte(s, "Optimiseur : Adam, learning rate 10⁻⁴, batch de 16", MARGE + 6.23, 4.5, 5.9, 0.4,
          16)

    # ---------------- 04 · SRResNet ----------------
    section(prs, "04", "SRResNet",
            "SRResNet est le générateur de SRGAN, entraîné seul avec la MSE. Il sert de "
            "référence forte et d'initialisation pour SRGAN.\nTransition : vue d'ensemble.")

    s = contenu(prs, "SRResNet", "SRResNet travaille en 32×32 et n'agrandit qu'à la fin",
                "Contrairement à SRCNN, SRResNet reste en 32 par 32 pendant presque tout le "
                "réseau : une convolution 9 par 9, puis 8 blocs résiduels, puis une convolution "
                "avec une connexion résiduelle globale. L'agrandissement se fait à la fin, par "
                "deux blocs pixel shuffle qui doublent chacun la taille. La sortie passe par un "
                "tanh pour être dans [−1, 1]. Nous avons gardé 8 blocs au lieu de 16 dans "
                "l'article.\nTransition : zoom sur un bloc résiduel.")
    architecture(s, [("Conv 9×9 + PReLU", "64×32×32", 64 * 32 * 32),
                     ("8 blocs résiduels", "64×32×32", 64 * 32 * 32),
                     ("Conv 3×3 + BN + saut global", "64×32×32", 64 * 32 * 32),
                     ("2 blocs pixel shuffle", "64×128×128", 64 * 128 * 128),
                     ("Conv 9×9 + tanh", "3×128×128", 3 * 128 * 128)],
                 "Image LR 3×32×32", "Image HR 3×128×128",
                 "959 427 paramètres · 1,67 G MAC par image · 21 convolutions", 3)

    s = contenu(prs, "SRResNet", "Un bloc résiduel n'apprend que la correction à ajouter",
                "Dans un bloc résiduel, l'entrée x passe par deux convolutions 3 par 3 avec "
                "BatchNorm et PReLU, puis on rajoute x à la sortie. Le bloc n'a donc qu'à apprendre "
                "la différence F(x) entre ce qu'il reçoit et ce qu'il doit produire. Le gradient "
                "passe aussi directement par le raccourci, ce qui permet d'empiler beaucoup de "
                "blocs sans que l'entraînement se bloque. PReLU est une ReLU dont la pente des "
                "valeurs négatives est apprise, une par canal.\nTransition : comment on agrandit.")
    noms = ["Conv 3×3", "BN", "PReLU", "Conv 3×3", "BN"]
    y_c, larg, gap = 4.3, 1.4, 0.36
    texte(s, "x", MARGE, y_c - 0.25, 0.5, 0.5, 20, police="mono", milieu=True)
    x = MARGE + 0.5 + gap
    trait(s, MARGE + 0.4, y_c, x - 0.05, y_c)
    for k, nom in enumerate(noms):
        rect(s, x, y_c - 0.6, larg, 1.2, "bloc", [(nom, 16, "texte", "texte", True)])
        texte(s, "64×32×32", x - 0.1, y_c + 0.68, larg + 0.2, 0.3, 14, "gris", "mono",
              centre=True)
        x += larg + gap
        trait(s, x - gap + 0.05, y_c, x - 0.05, y_c)
    x_plus = x
    cercle(s, x_plus, y_c - 0.35, 0.7, "accent", "+", 24)
    trait(s, x_plus + 0.75, y_c, x_plus + 0.75 + gap + 0.2, y_c)
    texte(s, "x + F(x)", x_plus + 0.75 + gap + 0.3, y_c - 0.25, 1.6, 0.5, 20, police="mono",
          milieu=True)
    # Raccourci : de x vers le « + », par-dessus les blocs
    y_haut = 2.55
    trait(s, MARGE + 0.25, y_c - 0.3, MARGE + 0.25, y_haut, pointe=False)
    trait(s, MARGE + 0.25, y_haut, x_plus + 0.35, y_haut, pointe=False)
    trait(s, x_plus + 0.35, y_haut, x_plus + 0.35, y_c - 0.4)
    texte(s, "raccourci : x est recopié tel quel", MARGE + 2.5, y_haut - 0.42, 5.0, 0.35, 16,
          "gris")
    texte(s, "F(x) : la correction apprise", MARGE + 2.5, y_c + 1.15, 5.0, 0.35, 16, "gris")
    texte(s, "73 856 poids de convolution + 640 de BN et PReLU = 74 432 paramètres par bloc",
          MARGE, 6.15, UTILE, 0.35, 16, "gris")

    s = contenu(prs, "SRResNet", "Le pixel shuffle transforme des canaux en pixels",
                "Pour doubler la taille, une convolution produit 4 fois plus de canaux : 256 au "
                "lieu de 64. Le pixel shuffle range ensuite ces canaux en damier : chaque groupe de "
                "4 canaux devient un bloc de 2 par 2 pixels. Le calcul a lieu à basse résolution, "
                "ce qui coûte peu, et c'est la convolution qui apprend comment remplir les "
                "nouveaux pixels. Dans le code, c'est tf.nn.depth_to_space.\nTransition : "
                "comparons SRCNN et SRResNet.")
    puces(s, ["Une convolution produit 4 fois plus de canaux (256)",
              "Chaque groupe de 4 canaux devient un bloc de 2×2 pixels",
              "Deux blocs successifs : 32 → 64 → 128"], w=4.7)
    image(s, FIG / "f15_pixel_shuffle.png", MARGE + 5.03, 2.0, 7.1, 4.2)
    legende(s, "Shi et al., 2016. Opération sans paramètre : tf.nn.depth_to_space(x, 2).",
            MARGE + 5.03, 6.3, 7.1)

    s = contenu(prs, "SRResNet", "SRResNet : 48 fois plus de paramètres, 5 fois plus de calculs",
                "SRResNet a presque 48 fois plus de paramètres que SRCNN, mais ne demande que 5 "
                "fois plus de calculs. La raison : SRCNN travaille en 128 par 128 dès la première "
                "couche, alors que SRResNet fait l'essentiel de son travail en 32 par 32, soit 16 "
                "fois moins de pixels. C'est l'argument principal pour agrandir à la fin.\n"
                "Transition : où sont les paramètres de SRResNet.")
    for j, (nom, valeurs) in enumerate([
            ("SRCNN", ["au début, par bicubique fixe", "3 convolutions",
                       "20 099 param. · 0,33 G MAC"]),
            ("SRResNet", ["à la fin, par pixel shuffle appris", "21 convolutions, 8 blocs",
                          "959 427 param. · 1,67 G MAC"])]):
        x = MARGE + j * (5.9 + 0.33)
        texte(s, nom, x, 2.1, 5.9, 0.4, 16, "accent", gras=True)
        for i, (critere, val) in enumerate(zip(["Agrandissement", "Profondeur", "Coût"],
                                               valeurs)):
            texte(s, critere, x, 2.8 + i * 1.15, 5.9, 0.3, 14, "gris")
            texte(s, val, x, 3.1 + i * 1.15, 5.9, 0.5, 20, police="mono" if i == 2 else "texte")
        filet(s, x, 2.6, 5.9)
    legende(s, "MAC : multiplication-addition, pour une image 32×32 → 128×128. Calcul à partir "
               "des tailles de noyaux et de tenseurs.", MARGE, 6.3)

    s = contenu(prs, "SRResNet", "62 % des paramètres sont dans les 8 blocs résiduels",
                "Les 8 blocs résiduels portent 62 pour cent des paramètres. Les deux blocs "
                "d'agrandissement en portent presque 31 pour cent, parce que chacun a une "
                "convolution de 64 vers 256 canaux. C'est donc sur ces deux postes qu'il faut agir "
                "pour alléger le générateur : moins de blocs, ou moins de filtres.\n"
                "Transition : passons à SRGAN.")
    total = 959427
    parts = [("8 blocs résiduels", 595456), ("2 blocs d'agrandissement", 295552),
             ("Conv 3×3 + BN après les blocs", 37184),
             ("Conv 9×9 d'entrée et de sortie, PReLU", 31235)]
    lignes = [["Partie du réseau", "Paramètres", "Part (%)"]]
    for nom, n in parts:
        lignes.append([nom, f"{n:,}".replace(",", " "),
                       f"{100 * n / total:.1f}".replace(".", ",")])
    lignes.append(["Total", "959 427", "100,0"])
    tableau(s, lignes, [6.0, 2.6, 2.2], numeriques={1, 2}, gras={(1, 2)})
    legende(s, "Comptage à partir de src/models/srresnet.py ; le total correspond à "
               "count_params() dans evaluate.py.", MARGE, 5.6)

    # ---------------- 05 · SRGAN ----------------
    section(prs, "05", "SRGAN",
            "SRGAN, de Ledig et al. en 2017, garde le même générateur que SRResNet mais change "
            "la façon de l'entraîner.\nTransition : le principe du jeu à deux réseaux.")

    s = contenu(prs, "SRGAN", "SRGAN met un générateur et un discriminateur en compétition",
                "Le générateur G est exactement SRResNet : il transforme l'image LR en image SR. "
                "Le discriminateur D reçoit soit une vraie image HR, soit une image SR, et doit "
                "dire laquelle est vraie. G est aussi comparé à l'image HR à travers VGG19, un "
                "réseau figé qui extrait des motifs. G progresse en trompant D, et D progresse en "
                "démasquant G.\nTransition : l'architecture du discriminateur.")
    y1 = 3.0
    texte(s, "Image LR 32×32", MARGE, y1 - 0.35, 1.5, 0.7, 16, milieu=True)
    rect(s, 2.4, y1 - 0.6, 2.0, 1.2, "accent",
         [("Générateur G", 16, "blanc", "texte", True), ("SRResNet", 14, "blanc", "mono", False)])
    trait(s, 2.0, y1, 2.35, y1)
    rect(s, 5.0, y1 - 0.6, 2.0, 1.2, "bloc",
         [("Image SR", 16, "texte", "texte", True), ("128×128", 14, "gris", "mono", False)])
    trait(s, 4.45, y1, 4.95, y1)
    rect(s, 7.9, y1 - 0.6, 2.2, 1.2, "bloc",
         [("Discriminateur D", 16, "texte", "texte", True), ("38 M param.", 14, "gris", "mono",
                                                               False)])
    trait(s, 7.05, y1, 7.85, y1)
    trait(s, 10.15, y1, 10.6, y1)
    texte(s, "vraie ou générée ?", 10.7, y1 - 0.35, 2.0, 0.7, 16, milieu=True)
    rect(s, 7.9, 4.9, 2.2, 1.0, "bloc",
         [("Image HR", 16, "texte", "texte", True), ("vraie photo", 14, "gris", "mono", False)])
    trait(s, 9.0, 4.85, 9.0, y1 + 0.65)
    rect(s, 5.0, 4.9, 2.0, 1.0, "bloc",
         [("VGG19 figé", 16, "texte", "texte", True), ("SR et HR", 14, "gris", "mono", False)])
    trait(s, 6.0, y1 + 0.65, 6.0, 4.85)
    trait(s, 7.85, 5.4, 7.05, 5.4)
    trait(s, 4.95, 5.4, 4.45, 5.4)
    texte(s, "perte de contenu", 2.4, 5.2, 2.0, 0.4, 16, "gris")
    legende(s, "Ledig et al., 2017. Les flèches montrent le passage des images ; les gradients "
               "remontent vers G et D séparément.", MARGE, 6.3)

    s = contenu(prs, "SRGAN", "Le discriminateur réduit l'image 128×128 à un seul score",
                "Le discriminateur est un classifieur binaire. Huit convolutions 3 par 3 font "
                "passer de 64 à 512 filtres, et une convolution sur deux a un pas de 2, ce qui "
                "divise la taille par deux : 128, 64, 32, 16, puis 8. On aplatit le tenseur 512 "
                "par 8 par 8, soit 32 768 valeurs, puis deux couches denses donnent un seul "
                "nombre, le logit. La couche dense de 1024 neurones porte à elle seule 88 pour "
                "cent des 38 millions de paramètres. Il utilise LeakyReLU 0,2 et de la "
                "BatchNorm.\nTransition : sa fonction de perte.")
    architecture(s, [("2 Conv, 64 filtres", "64×64×64", 64 * 64 * 64),
                     ("2 Conv, 128 filtres", "128×32×32", 128 * 32 * 32),
                     ("2 Conv, 256 filtres", "256×16×16", 256 * 16 * 16),
                     ("2 Conv, 512 filtres", "512×8×8", 512 * 8 * 8),
                     ("Dense 1024", "1024", 1024)],
                 "Image HR ou SR 3×128×128", "Dense 1 : logit",
                 "38,2 M paramètres, dont 33,6 M (88 %) dans la couche Dense 1024", 4)

    s = contenu(prs, "SRGAN", "Le discriminateur apprend à séparer vraies et fausses images",
                "D est entraîné avec l'entropie croisée binaire. Le premier terme est petit quand "
                "D donne un score élevé aux vraies images, le second quand il donne un score bas "
                "aux images générées. Dans le code, la sigmoïde n'est pas dans le réseau : la perte "
                "est calculée avec from_logits=True, ce qui est plus stable numériquement.\n"
                "Transition : la perte du générateur.")
    image(s, FIG / "eq_d.png", MARGE, 2.3, w=10.5)
    for k, (gauche, droite_) in enumerate([
            ("D(·) : logit du discriminateur", "σ : sigmoïde, ramène le logit dans [0, 1]"),
            ("Iᴴᴿ : vraie image 128×128", "G(Iᴸᴿ) : image générée à partir de l'entrée LR")]):
        texte(s, gauche, MARGE, 4.0 + k * 0.5, 5.9, 0.4, 16)
        texte(s, droite_, MARGE + 6.23, 4.0 + k * 0.5, 5.9, 0.4, 16)

    s = contenu(prs, "SRGAN", "Le générateur doit ressembler à la cible et tromper D",
                "La perte de G a deux termes. Le premier est la perte de contenu : une MSE, non "
                "pas sur les pixels, mais sur les cartes de features VGG, divisées par 12,75 "
                "comme dans l'article pour garder un ordre de grandeur raisonnable. Le second est "
                "la perte adverse : G veut que D réponde « vrai » sur ses images. Elle est "
                "pondérée par 10 puissance moins 3 pour ne pas déstabiliser l'entraînement.\n"
                "Transition : pourquoi comparer des features VGG.")
    image(s, FIG / "eq_g.png", MARGE, 2.3, w=UTILE)
    texte(s, "φ(·) : features VGG19 à la couche block5_conv4", MARGE, 4.0, 5.9, 0.4, 16)
    texte(s, "12,75 : mise à l'échelle des features", MARGE, 4.5, 5.9, 0.4, 16)
    texte(s, "10⁻³ : poids de la perte adverse", MARGE + 6.23, 4.0, 5.9, 0.4, 16)
    texte(s, "Second terme : G veut que D réponde « vrai »", MARGE + 6.23, 4.5, 5.9, 0.4, 16)

    s = contenu(prs, "SRGAN", "La perte VGG compare des motifs, pas des pixels",
                "VGG19 est un classifieur entraîné sur ImageNet, que l'on n'entraîne jamais ici. "
                "On le coupe à la couche block5_conv4 : pour une image 128 par 128, on obtient une "
                "carte de 512 canaux en 8 par 8. Deux images décalées d'un pixel ont des features "
                "proches alors que leur MSE pixel est grande. Cette perte tolère donc des détails "
                "un peu déplacés, ce qui autorise des textures nettes. Revers : la carte 8 par 8 "
                "contraint peu les couleurs et les pixels fins.\nTransition : comment on "
                "enchaîne les deux entraînements.")
    puces(s, ["VGG19 pré-entraîné sur ImageNet, jamais mis à jour",
              "Comparer des motifs tolère des détails un peu déplacés",
              "Carte 8×8 : couleurs et pixels fins peu contraints"], w=4.7)
    x0 = MARGE + 5.03
    for k, (nom, dim) in enumerate([("Image SR ou HR", "3×128×128"),
                                    ("VGG19 jusqu'à block5_conv4", "16 conv · 4 pooling"),
                                    ("Carte de features", "512×8×8")]):
        x = x0 + k * 2.45
        rect(s, x, 3.2, 2.05, 1.5, "accent" if k == 1 else "bloc",
             [(nom, 16, "blanc" if k == 1 else "texte", "texte", True),
              (dim, 14, "blanc" if k == 1 else "gris", "mono", False)])
        if k < 2:
            trait(s, x + 2.1, 3.95, x + 2.4, 3.95)
    texte(s, "MSE entre la carte de SR et celle de HR", x0, 5.0, 7.1, 0.4, 16, "gris")

    s = contenu(prs, "SRGAN", "SRGAN part d'un SRResNet déjà entraîné en MSE",
                "Étape 1 : SRResNet est entraîné 40 époques avec la MSE ; on garde les poids de "
                "la meilleure époque en validation, la 39e. Étape 2 : ces poids initialisent G, "
                "D part de zéro, et on entraîne SRGAN 15 époques. À la moitié, le learning rate "
                "est divisé par 10. Partir d'un générateur déjà bon évite que le GAN parte dans "
                "une mauvaise direction au début.\nTransition : à quoi ressemble une étape "
                "d'entraînement dans le code.")
    y_l = 4.2
    trait(s, 0.9, y_l, 12.4, y_l, "texte", 1.5, pointe=False)
    jalons = [("SRResNet · ép. 1", "Poids aléatoires, perte MSE"),
              ("SRResNet · ép. 39", "Meilleur PSNR val. : 27,79 dB"),
              ("SRGAN · ép. 1", "G = ces poids, D aléatoire"),
              ("SRGAN · ép. 8", "Learning rate 10⁻⁴ → 10⁻⁵"),
              ("SRGAN · ép. 15", "Fin : PSNR val. 24,52 dB")]
    for k, (date, lib) in enumerate(jalons):
        xc = 1.3 + k * 2.65
        cercle(s, xc - 0.12, y_l - 0.12, 0.24, "accent" if k == 2 else "texte", "", 10)
        texte(s, date, xc - 1.15, y_l - 0.65, 2.3, 0.35, 14, police="mono", centre=True)
        texte(s, lib, xc - 1.15, y_l + 0.35, 2.3, 0.8, 16, centre=True)
    texte(s, "Étape 1 : SRResNet seul (MSE), 40 époques", 0.9, 2.5, 5.2, 0.4, 16, "accent")
    texte(s, "Étape 2 : SRGAN (VGG + adverse), 15 époques", 6.4, 2.5, 6.0, 0.4, 16, "accent")
    legende(s, "Phase test, 5 000 images d'entraînement, batch de 16 ; environ 130 s par époque "
               "de SRGAN sur GPU T4 (historique.csv).", MARGE, 6.3)

    s = contenu(prs, "SRGAN", "Chaque étape met à jour D, puis G",
                "Voici l'étape d'entraînement de train_srgan.py. G génère sr, D note les vraies "
                "et les fausses images. On calcule les deux pertes sous deux GradientTape "
                "distinctes : chaque réseau n'est mis à jour qu'avec le gradient de sa propre "
                "perte. D ne voit jamais la perte de G et inversement.\nTransition : passons aux "
                "résultats.")
    code = ["def etape(lr, hr):",
            "    with tf.GradientTape() as tape_g, tf.GradientTape() as tape_d:",
            "        sr = generateur(lr, training=True)",
            "        logits_vrais = discriminateur(hr, training=True)",
            "        logits_faux = discriminateur(sr, training=True)",
            "        perte_contenu = perte_contenu_vgg(vgg, hr, sr)",
            "        perte_adv = perte_adverse_generateur(logits_faux)",
            "        perte_g = perte_contenu + config.ADV_WEIGHT * perte_adv",
            "        perte_d = perte_discriminateur(logits_vrais, logits_faux)",
            "    vars_d = discriminateur.trainable_variables",
            "    grads_d = tape_d.gradient(perte_d, vars_d)",
            "    opt_d.apply_gradients(zip(grads_d, vars_d))",
            "    vars_g = generateur.trainable_variables",
            "    grads_g = tape_g.gradient(perte_g, vars_g)",
            "    opt_g.apply_gradients(zip(grads_g, vars_g))"]
    y_ligne = bloc_code(s, code, MARGE, 2.0, 7.1, marquees=(7, 11))
    texte(s, "Perte de G : contenu VGG + 10⁻³ × adverse", 8.2, y_ligne(7) - 0.1, 4.5, 0.7, 16)
    texte(s, "D est mis à jour en premier, avec son seul gradient", 8.2, y_ligne(11) - 0.1, 4.5,
          0.7, 16)
    legende(s, "Adapté de src/train_srgan.py (fonction etape) : variables vars_d et vars_g "
               "ajoutées pour tenir en largeur.", MARGE, 6.3)

    # ---------------- 06 · Résultats ----------------
    section(prs, "06", "Résultats",
            "Tous les résultats qui suivent viennent de la phase test : 5 000 images "
            "d'entraînement et 500 images de test.\nTransition : le tableau des métriques.")

    s = contenu(prs, "Résultats", "SRResNet gagne en PSNR, SRGAN gagne en LPIPS",
                "Sur les 500 images de test, SRResNet a le meilleur PSNR et le meilleur SSIM : "
                "c'est le plus fidèle au pixel près. SRGAN a de loin le meilleur LPIPS, la distance "
                "perceptuelle, mais son PSNR passe même sous celui du bicubique. LPIPS compare des "
                "features d'AlexNet : plus il est bas, plus les images se ressemblent pour un "
                "humain.\nTransition : ces deux métriques visualisées ensemble.")
    tableau(s, [["Méthode", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "Paramètres"],
                ["Bicubique", "26,14", "0,786", "0,322", "0"],
                ["SRCNN", "27,31", "0,820", "0,199", "20 099"],
                ["SRResNet", "28,11", "0,838", "0,150", "959 427"],
                ["SRGAN", "24,81", "0,729", "0,084", "959 427"]],
            [3.0, 2.3, 2.0, 2.0, 2.4], numeriques={1, 2, 3, 4},
            gras={(3, 1), (3, 2), (4, 3)}, rouges={(4, 3)})
    legende(s, "Jeu de test CelebA, 500 images, modèles entraînés sur 5 000 images (phase test). "
               "PSNR et SSIM en RGB, LPIPS avec AlexNet.", MARGE, 5.1)

    s = contenu(prs, "Résultats", "Aucune méthode ne gagne sur les deux métriques",
                "Sur ce graphique, le coin idéal est en bas à droite : PSNR élevé et LPIPS bas. "
                "Aucune méthode n'y est. SRResNet est le meilleur en PSNR, SRGAN le meilleur en "
                "LPIPS. C'est le compromis perception-distorsion de Blau et Michaeli : à partir "
                "d'un certain point, gagner en réalisme oblige à perdre en fidélité au pixel.\n"
                "Transition : ce que cela donne visuellement.")
    image(s, FIG / "f28_perception_distorsion.png", MARGE, 2.0, UTILE, 4.2)
    legende(s, "Moyennes sur les 500 images de test (phase test). Blau et Michaeli, 2018.",
            MARGE, 6.3)

    s = contenu(prs, "Résultats", "SRGAN produit des visages nettement plus nets",
                "Sur ces deux visages, bicubique, SRCNN et SRResNet restent flous, surtout sur les "
                "yeux et les cheveux. SRGAN redonne des mèches, des cils et des reflets, mais son "
                "PSNR est le plus bas des quatre. On voit aussi de petites erreurs, comme sur la "
                "bouche du premier visage.\nTransition : regardons de plus près.")
    grille_images(s, "t_grille", [1, 3], ["LR 32×32", "Bicubique", "SRCNN", "SRResNet", "SRGAN", "HR (cible)"],
                  [["", "26,3 / 0,342", "27,6 / 0,223", "28,3 / 0,152", "24,8 / 0,064", ""],
                   ["", "31,1 / 0,206", "32,7 / 0,119", "33,8 / 0,082", "28,8 / 0,037", ""]],
                  1.6, y=1.95)
    legende(s, "Sous chaque image : PSNR (dB) / LPIPS. Jeu de test CelebA, phase test.",
            MARGE, 6.4)

    s = contenu(prs, "Résultats", "En zoom, SRGAN invente des textures et du bruit",
                "En zoom sur les yeux, SRGAN produit un bruit coloré qui n'existe pas dans "
                "l'image d'origine. Sur les cheveux, il invente une texture plausible mais pas les "
                "vraies mèches. C'est l'hallucination de détails. Je pense que la perte VGG seule, "
                "sans terme sur les pixels, contraint trop peu les couleurs fines.\nTransition : "
                "les courbes d'entraînement.")
    for i, zone in enumerate(["yeux", "cheveux"]):
        texte(s, zone, MARGE, 2.45 + i * 1.3 + 0.35, 1.0, 0.4, 14, "gris")
    gauche = MARGE + 1.1
    for j, t in enumerate(["Bicubique", "SRCNN", "SRResNet", "SRGAN", "HR (cible)"]):
        x = gauche + j * 2.2
        texte(s, t, x, 2.0, 2.05, 0.3, 14, gras=True, centre=True)
        for i in range(2):
            s.shapes.add_picture(str(FIG / f"t_zoom_{i}_{j}.png"), Inches(x), Inches(2.45 + i * 1.3),
                                 Inches(2.05), Inches(2.05 * 152 / 353))
    legende(s, "Image n° 44 du jeu de test, "
               "zones de config.ZOOM_BOXES agrandies.", MARGE, 5.2)

    s = contenu(prs, "Résultats", "SRResNet progressait encore après 40 époques",
                "SRCNN converge vite et plafonne vers 27 dB en validation. SRResNet part plus bas "
                "mais le dépasse dès l'époque 20 environ, et sa courbe de validation monte encore "
                "à l'époque 40 : il est sous-entraîné. Sa courbe de validation oscille, ce qui "
                "vient probablement de la BatchNorm.\nTransition : la dynamique du GAN.")
    puces(s, ["SRCNN plafonne vers 27,0 dB en validation",
              "SRResNet atteint 27,8 dB et monte encore",
              "La validation oscille : effet probable de la BatchNorm"], w=4.7)
    image(s, FIG / "f31_courbes_mse.png", MARGE + 5.03, 2.0, 7.1, 4.2)
    legende(s, "PSNR en dB, entraînement 5 000 images, validation 500 images (historique.csv).",
            MARGE + 5.03, 6.3, 7.1)

    s = contenu(prs, "Résultats", "Le discriminateur prend le dessus au fil des époques",
                "La précision de D sur les vraies images passe de 83 à 99 pour cent : D distingue "
                "de mieux en mieux les images générées. En parallèle, le PSNR de validation chute "
                "dès la première époque, de 27,8 à 25,4 dB, puis reste vers 24,5 dB. Un "
                "discriminateur trop fort est un signe à surveiller dans un GAN.\nTransition : "
                "combien coûte chaque méthode.")
    puces(s, ["Précision de D : 83 % → 99 % en 15 époques",
              "PSNR validation : 27,8 dB au départ, 24,5 dB à la fin",
              "Un D trop fort est un signe à surveiller"], w=4.7)
    image(s, FIG / "f32_srgan_dynamique.png", MARGE + 5.03, 2.0, 7.1, 4.2)
    legende(s, "Historique de srgan_test ; 27,8 dB = meilleur SRResNet, point de départ de G.",
            MARGE + 5.03, 6.3, 7.1)

    s = contenu(prs, "Résultats", "Le gain de qualité coûte 48 fois plus de paramètres",
                "SRCNN tient en 80 kilo-octets, SRResNet et SRGAN en 3,8 mégaoctets en float32. "
                "Les temps CPU viennent de Colab : SRResNet et SRGAN ont exactement le même "
                "réseau, donc l'écart entre 195 et 285 millisecondes est du bruit de mesure. Il "
                "faudra refaire ces mesures sur la machine de la démo.\nTransition : les cas "
                "d'échec.")
    tableau(s, [["Méthode", "Paramètres", "Taille (Mo)", "Calcul (G MAC)", "Temps CPU (ms)"],
                ["Bicubique", "0", "0,00", "—", "0,5"],
                ["SRCNN", "20 099", "0,08", "0,33", "54,6"],
                ["SRResNet", "959 427", "3,84", "1,67", "194,9"],
                ["SRGAN", "959 427", "3,84", "1,67", "285,4"]],
            [3.0, 2.3, 2.2, 2.3, 2.3], numeriques={1, 2, 3, 4})
    legende(s, "Taille = paramètres × 4 octets (float32). Temps : médiane de 30 passages pour "
               "une image 32×32, CPU Colab partagé.", MARGE, 5.1)
    legende(s, "L'écart de temps SRResNet / SRGAN (même réseau) est du bruit de mesure.", MARGE,
            5.45)

    s = contenu(prs, "Résultats", "Chapeaux, lunettes et cheveux complexes restent difficiles",
                "Sur le chapeau de paille, aucune méthode ne retrouve le motif tressé : SRGAN "
                "invente une texture, mais pas la bonne. Sur la chevelure rousse, SRGAN donne un "
                "résultat spectaculaire, mais les mèches sont inventées. Ces exemples ont été "
                "choisis parmi les pires LPIPS de SRGAN.\nTransition : l'effet des accessoires "
                "en chiffres.")
    grille_images(s, "t_echec", [1, 3], ["LR 32×32", "Bicubique", "SRCNN", "SRResNet", "SRGAN", "HR (cible)"],
                  [["", "22,9 / 0,487", "24,2 / 0,319", "25,0 / 0,278", "23,4 / 0,212", ""],
                   ["", "19,8 / 0,536", "20,2 / 0,450", "20,6 / 0,385", "18,8 / 0,172", ""]],
                  1.6, y=1.95)
    legende(s, "Sous chaque image : PSNR (dB) / LPIPS. Jeu de test CelebA, phase test.",
            MARGE, 6.4)

    s = contenu(prs, "Résultats", "Un chapeau coûte environ 1 dB, des lunettes beaucoup moins",
                "J'ai comparé le PSNR moyen des visages avec et sans accessoire, grâce aux "
                "attributs de CelebA. Un chapeau fait perdre entre 0,5 et 1,2 dB selon la méthode, "
                "des lunettes moins de 0,5 dB. Mais il n'y a que 24 images avec chapeau et 27 avec "
                "lunettes : ces écarts sont indicatifs.\nTransition : les limites.")
    puces(s, ["Chapeau : de −0,5 à −1,2 dB selon la méthode",
              "Lunettes : moins de 0,5 dB de perte",
              "24 et 27 images seulement : écarts indicatifs"], w=4.7)
    image(s, FIG / "f35_sous_groupes.png", MARGE + 5.03, 2.0, 7.1, 4.2)
    legende(s, "PSNR moyen avec l'accessoire moins PSNR moyen sans (500 images de test, "
               "attributs CelebA).", MARGE + 5.03, 6.3, 7.1)

    # ---------------- 07 · Limites et suite ----------------
    section(prs, "07", "Limites et suite",
            "Pour finir : ce que ces résultats ne montrent pas, et ce qu'il reste à faire.\n"
            "Transition : les limites.")

    s = contenu(prs, "Limites et suite", "Un visage net n'est pas forcément un visage vrai",
                "SRGAN invente des détails : il ne faut jamais l'utiliser pour identifier "
                "quelqu'un. Nos images LR sont fabriquées en bicubique, alors que les vraies "
                "photos de mauvaise qualité ont du flou, du bruit et de la compression. Enfin, "
                "tous ces chiffres viennent de la phase test, sur 5 000 images. CelebA n'a pas "
                "d'attribut de couleur de peau, donc ce biais ne se mesure pas avec ces "
                "données.\nTransition : ce que je retiens.")
    puces(s, ["SRGAN invente des détails : inutilisable pour identifier quelqu'un",
              "Dégradation bicubique artificielle : moins bon sur de vraies photos",
              "Résultats de la phase test (5 000 images), pas encore finaux"], w=9.0)

    s = contenu(prs, "Limites et suite", "Trois idées à retenir de cette comparaison",
                "Premièrement, l'endroit où l'on agrandit compte autant que la taille du réseau. "
                "Deuxièmement, la MSE donne le meilleur PSNR mais des visages lisses. "
                "Troisièmement, le GAN rend les visages nets au prix de détails inventés.\n"
                "Transition : les prochaines étapes.")
    messages = ["Agrandir à la fin coûte bien moins cher qu'agrandir au début",
                "La MSE maximise le PSNR mais produit des visages lisses",
                "Le GAN rend les visages nets au prix de détails inventés"]
    for k, m in enumerate(messages):
        y = 2.3 + k * 1.25
        texte(s, f"0{k + 1}", MARGE, y, 0.9, 0.6, 24, "accent", "mono")
        texte(s, m, MARGE + 1.0, y, 11.0, 0.6, 24)

    s = contenu(prs, "Limites et suite", "Trois chantiers avant les résultats finaux",
                "D'abord entraîner la phase finale sur 30 000 images, ce qui demande environ 5 "
                "heures de GPU. Ensuite ajouter à SRGAN un petit terme de perte sur les pixels "
                "pour limiter le bruit coloré. Enfin refaire les mesures de taille et de temps de "
                "façon homogène, sur la machine de la démo.\nTransition : les références.")
    puces(s, ["Entraîner la phase finale sur 30 000 images",
              "Ajouter une perte pixel à SRGAN pour limiter le bruit",
              "Remesurer taille et temps sur la machine de démo"])

    s = contenu(prs, "Références", "Les articles et le code sur lesquels repose le projet",
                "Les trois articles d'architecture sont SRCNN, le pixel shuffle d'ESPCN et SRGAN. "
                "Blau et Michaeli expliquent le compromis perception-distorsion, Zhang et al. "
                "définissent LPIPS. Le code s'inspire du dépôt de Martin Krasser.\nFin.")
    refs = ["C. Dong, C. C. Loy, K. He, X. Tang. Image Super-Resolution Using Deep "
            "Convolutional Networks. IEEE TPAMI, 2016.",
            "W. Shi et al. Real-Time Single Image and Video Super-Resolution Using an Efficient "
            "Sub-Pixel Convolutional Neural Network. CVPR, 2016.",
            "C. Ledig et al. Photo-Realistic Single Image Super-Resolution Using a Generative "
            "Adversarial Network. CVPR, 2017.",
            "Y. Blau, T. Michaeli. The Perception-Distortion Tradeoff. CVPR, 2018.",
            "R. Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual "
            "Metric. CVPR, 2018.",
            "M. Krasser. super-resolution (TensorFlow 2). github.com/krasserm/super-resolution."]
    for k, r in enumerate(refs):
        texte(s, f"{k + 1}.", MARGE, 2.0 + k * 0.72, 0.4, 0.6, 14, police="mono")
        texte(s, r, MARGE + 0.45, 2.0 + k * 0.72, 11.5, 0.65, 14)

    prs.save(SORTIE)
    print("Deck écrit :", SORTIE, "-", len(prs.slides), "slides")


if __name__ == "__main__":
    construire()
