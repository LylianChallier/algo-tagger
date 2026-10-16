# Classification d'exercices d'algorithmique (Codeforces)

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20OvR-F7931E?logo=scikitlearn&logoColor=white)
![uv](https://img.shields.io/badge/deps-uv-6E56CF)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![CLI](https://img.shields.io/badge/CLI-typer-009688)

Prédire les **37 tags** d'un exercice Codeforces (classification multi-label) à partir de son énoncé, de ses spécifications d'entrée/sortie, de la solution Python et de sa difficulté.

## Résultats (test figé, 1 015 problèmes)

| Périmètre | MF1 | mF1 | PR-AUC |
|---|---|---|---|
| 37 tags | 0,404 [0,377 ; 0,443] | 0,531 [0,515 ; 0,544] | 0,415 [0,401 ; 0,476] |
| top-20 | 0,533 [0,512 ; 0,548] | 0,539 [0,523 ; 0,552] | 0,546 [0,527 ; 0,574] |
| 8 tags du sujet | 0,635 [0,591 ; 0,673] | 0,625 [0,601 ; 0,658] | 0,663 [0,624 ; 0,709] |

Intervalles à 95 % par bootstrap des problèmes du test. Les seuils de décision sont appris sur les prédictions hors-fold du train ; le test n'a servi qu'à la mesure finale (et à comparer trois variantes de features : les chiffres sont donc légèrement optimistes).

| F1 par tag | Ablation des sources de features |
|---|---|
| ![F1 par tag](reports/figures/f1_par_tag.png) | ![Ablation](reports/figures/ablation.png) |

Les tags à fort signal lexical (`interactive`, `games`, `trees`, `strings`) sont bien prédits ; les tags très rares (`schedules`, `2-sat`, `meet-in-the-middle`) restent hors de portée avec 1 à 4 exemples de test. Les autres figures sont dans [reports/figures/](reports/figures/).

## Méthode

1. **Énoncé** : TF-IDF (unigrammes + bigrammes, `sublinear_tf`) après nettoyage du LaTeX `$$$`.
2. **Spécifications d'entrée/sortie et notes** : un TF-IDF par champ, poids réduit.
3. **Code** : TF-IDF sur les identifiants et appels de bibliothèque.
4. **AST** : types de nœuds, paires parent>enfant (`For>For`), appels (`CALL_heappush`), imports, `MOD_OP`, récursivité, puis TF-IDF. Les 18 % de codes Python 2 sont convertis avec `2to3` (`print x`, `xrange`...) pour que `ast.parse` fonctionne.
5. **Difficulté** (imputée par la médiane + indicateur de valeur manquante) et, en option, tokens de contraintes (`1 \le n \le 2 \cdot 10^5` → `BOUND_n_1e5`).
6. **Classifieur** : une régression logistique par tag (one-vs-rest, `class_weight="balanced"`), $p_k(x)=\sigma(w_k^\top x+b_k)$.
7. **Décision** : le tag $k$ est prédit si $p_k(x)\ge\tau_k$, avec un seuil $\tau_k$ par tag maximisant son F1 sur les probabilités hors-fold.

Un méta-modèle de stacking (probabilités hors-fold de tous les tags) est disponible mais n'améliore pas la LR simple (PR-AUC 0,364 contre 0,403 en CV) : il est désactivé par défaut.

**Métriques.** MF1 (macro-F1, sensible aux tags rares), mF1 (micro, dominée par les tags fréquents) et PR-AUC macro (indépendante du seuil), plus un rapport par tag (précision, rappel, F1, PR-AUC, support).

## Installation

```bash
uv sync
```

Les données ne sont pas versionnées : placer les `sample_*.json` dans `code_classification_dataset/`.

## Utilisation (CLI)

```bash
uv run tagger train                          # ~25 s : entraîne, règle les seuils, sauvegarde models/tagger.joblib
uv run tagger predict fichier.json           # tags prédits + probabilités
uv run tagger evaluate code_classification_dataset   # MF1, mF1, PR-AUC + rapport par tag
```

`evaluate` ne garde que les problèmes du test figé (`data/splits/test_ids.txt`) s'il y en a dans le dossier ; sinon il évalue tout le dossier. Mesuré : `predict` ≈ 1 s, `evaluate` sur les 1 015 problèmes du test ≈ 4 s (conversion Python 2 parallélisée).

## Reproduire les résultats

- [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb) : exploration, réglage de C et sélection des features.
- [notebooks/03_final_method.ipynb](notebooks/03_final_method.ipynb) : la méthode pas à pas, les figures et la comparaison à la littérature.
- [notebooks/02_reproduce.ipynb](notebooks/02_reproduce.ipynb) : rejoue toutes les expériences ; l'historique des métriques est dans `reports/metrics_history.jsonl`.
- Paramètres de la LR : [configs/logreg.json](configs/logreg.json) (choisis par CV).

## Structure

```
src/tagger/
├── data.py         chargement, nettoyage LaTeX, 2to3, split figé, folds
├── features.py     TF-IDF par champ, tokens AST, tokens de contraintes
├── models.py       LR one-vs-rest, paramètres sauvegardés
├── evaluate.py     MF1 / mF1 / PR-AUC, seuils, rapport par tag, bootstrap
├── experiments.py  ajout successif de features, historique
├── stacking.py     méta-modèle (optionnel)
├── pipeline.py     seuils hors-fold + ajustement + prédiction
├── plots.py        graphiques (PNG + SVG)
└── cli.py          train / predict / evaluate
tests/              pytest : contraintes, AST, métriques, données
```

## Tests et qualité

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Repères de la littérature (top-20, indicatif)

Données et splits différents, et les articles n'utilisent que l'énoncé. Notre modèle énoncé seul obtient un MF1 top-20 de 0,445 (test) ; le modèle complet 0,533.

| Source | MF1 top-20 |
|---|---|
| Athavale et al. 2019, SVM TF-IDF / CNN / humains | 0,347 / 0,373 / 0,427 |
| Kim et al. 2024, BigBird / XGBoost | 0,428 / 0,431 |

## Limites et pistes

Annotations bruitées (38 % seulement des `trees` sont aussi `graphs`), tags rares instables, une seule solution par problème. Pistes : XGBoost sur TF-IDF après sélection chi², embeddings figés, split temporel.
