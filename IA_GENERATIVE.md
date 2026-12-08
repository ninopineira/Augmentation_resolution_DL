# Usage d'outils d'IA générative

À signaler dans la présentation (diapositive « Codes repris, modifications et IA générative »).
Tenir ce fichier à jour à chaque nouvelle utilisation.

| Date | Outil | Ce que l'IA a produit | Ce que nous avons vérifié ou modifié |
|---|---|---|---|
| 2026-11-22 | Claude Code (Anthropic, Claude Opus 5.5) | Première version de tout le code : `config.py`, `src/` (données, modèles, pertes, entraînements, évaluation, figures), `demo/app.py`, les 6 notebooks de `notebooks/`, `README.md`, `MODIFICATIONS.md`, à partir de notre cahier des charges `SPEC.md` | *À compléter par le binôme : relecture ligne par ligne, premiers tests sur Colab, corrections apportées* |

## Points à vérifier nous-mêmes (pour pouvoir tout expliquer à l'oral)
- Le prétraitement des paires LR/HR (`src/data.py`) et les plages de valeurs ([0, 1] en entrée, [-1, 1] en sortie).
- La perte VGG (`src/losses.py`) : prétraitement ImageNet et facteur 1/12,75.
- L'étape d'entraînement de SRGAN (`src/train_srgan.py`) : quel gradient met à jour quel réseau.
- Le calcul des métriques (`src/evaluate.py`) : mêmes images et même échelle pour toutes les méthodes.
