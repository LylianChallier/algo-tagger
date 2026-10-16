# Classification d'exercices d'algorithmique (Codeforces)

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20OvR-F7931E?logo=scikitlearn&logoColor=white)
![uv](https://img.shields.io/badge/deps-uv-6E56CF)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![CLI](https://img.shields.io/badge/CLI-typer-009688)

Prédire les **37 tags** d'un exercice Codeforces (classification multi-label) à partir de son énoncé, de ses spécifications d'entrée/sortie et d'une solution Python.

## Démarche

1. **Lire les papiers** : Lobanov et al. 2023 (énoncé + code, GGNN) et Kim et al. 2024 (énoncé seul, BigBird vs XGBoost).
2. **Explorer les données**, en particulier la sous-représentation des tags (de 35 % à 0,1 %).
3. **Ajouter les sources une à une**, toujours avec la même tête (une régression logistique par tag, seuil par tag réglé hors-fold) :

| # | Modèle | Représentation |
|---|---|---|
| 1 | `statement` | TF-IDF de l'énoncé |
| 2 | `code` | TF-IDF du code + tokens AST (`For>For`, `CALL_heappush`, `MOD_OP`...) |
| 3 | `statement+code` | 1 + 2 |
| 4 | `statement+code+specs` | 3 + TF-IDF des spécifications d'entrée/sortie (**retenu**) |
| 5 | `bert`, `sbert` | embeddings BERT / Sentence-BERT figés de l'énoncé |

4. **Comparer** les modèles et **expliquer** pourquoi certains tags sont mal prédits.

## Résultats (test figé, 1 015 problèmes)

| Modèle | PR-AUC 37 | MF1 37 | mF1 37 | acc 37 | P 37 | R 37 | PR-AUC top-20 | MF1 top-20 | mF1 top-20 | acc top-20 | P top-20 | R top-20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Énoncé TF-IDF | 0,318 | 0,336 | 0,411 | 0,269 | 0,304 | 0,467 | 0,421 | 0,445 | 0,445 | 0,298 | 0,389 | 0,578 |
| Code + AST | 0,294 | 0,291 | 0,455 | 0,315 | 0,263 | 0,360 | 0,445 | 0,454 | 0,483 | 0,339 | 0,395 | 0,553 |
| Énoncé + code | 0,387 | 0,385 | 0,512 | 0,367 | 0,357 | 0,455 | 0,522 | 0,523 | 0,526 | 0,378 | 0,480 | 0,597 |
| **+ specs** | **0,405** | **0,406** | **0,525** | **0,379** | **0,397** | 0,458 | **0,539** | **0,532** | **0,536** | **0,388** | **0,500** | **0,599** |
| BERT figé | 0,272 | 0,291 | 0,385 | 0,250 | 0,245 | 0,419 | 0,361 | 0,402 | 0,413 | 0,272 | 0,334 | 0,568 |
| Sentence-BERT figé | 0,317 | 0,330 | 0,396 | 0,258 | 0,292 | 0,496 | 0,420 | 0,447 | 0,452 | 0,308 | 0,390 | 0,572 |

PR-AUC macro, F1 macro (MF1) et micro (mF1), accuracy de Jaccard, précision et rappel macro ; sur les 37 tags et sur les 20 tags les plus fréquents du train. C et les seuils sont réglés par CV 5 folds sur le train ; le test ne sert qu'à la mesure. Intervalles bootstrap dans le notebook 02.

| Modèles | PR-AUC par tag |
|---|---|
| ![Comparaison](reports/figures/comparaison_modeles.png) | ![PR-AUC par tag](reports/figures/pr_auc_par_tag_modele.png) |

**À retenir.** L'énoncé réussit les tags de *thème* (`games`, `probabilities`, `geometry`, `trees`), le code les tags de *méthode* (`dp`, `binary search`, `sortings`, `dsu`) : leur fusion est le seul gain net (+0,07 de PR-AUC). BERT figé n'apporte rien par rapport au TF-IDF de l'énoncé (PR-AUC par tag corrélées à 0,98). Les tags mal prédits sont rares (moins de 10 positifs de test), sans signal lexical (`brute force`, `implementation`), résolubles par d'autres méthodes que la solution fournie (`two pointers`, `ternary search`), ou annotés de façon incohérente (38 % des `trees` seulement sont `graphs`).

## Repères de la littérature (non comparables)

| Papier | Périmètre | Modèle | PR-AUC | F1 macro |
|---|---|---|---|---|
| Lobanov et al. 2023 | 30 tags, énoncé | BERT fine-tuné | 0,273 | 0,308 |
| Lobanov et al. 2023 | 30 tags, énoncé + centaines de solutions C++ | BERT + GGNN | 0,542 | 0,532 |
| Kim et al. 2024 | top-20, énoncé | XGBoost / BigBird fine-tuné | – | 0,431 / 0,428 |

Autres problèmes, autres tags, split chronologique chez Lobanov : ces chiffres donnent un ordre de grandeur, pas un classement.

## Installation

```bash
uv sync
```

Les données ne sont pas versionnées : placer les `sample_*.json` dans `code_classification_dataset/`.

## Utilisation (CLI)

La CLI sert le modèle retenu (`statement+code+specs`). Le test est décrit par un fichier texte, un identifiant par ligne (`src_uid` ou nom de fichier `sample_<i>.json`) ; par défaut, le test figé `data/splits/test_ids.txt`.

```bash
uv run tagger train                                   # ~20 s : entraîne sur tout ce qui n'est pas dans le test
uv run tagger predict fichier.json                    # tags prédits + probabilités d'un problème
uv run tagger evaluate code_classification_dataset    # prédit le test figé, 6 métriques x (37 tags, top-20) + rapport par tag
```

Avec un autre jeu de test :

```bash
uv run tagger train --test-ids mon_test.txt
uv run tagger evaluate code_classification_dataset mon_test.txt --predictions reports/predictions.csv
```

`--predictions` écrit un CSV (vrais tags, tags prédits, probabilité de chaque tag). `evaluate` prévient si des problèmes évalués ont servi à l'entraînement ; `--all` évalue tout le dossier. Mesuré : `predict` ≈ 1 s, `evaluate` sur les 1 015 problèmes du test ≈ 4 s.

## Reproduire

- [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb) : lecture des papiers, exploration, sous-représentation.
- [notebooks/02_modeles.ipynb](notebooks/02_modeles.ipynb) : réglage de C, les cinq modèles, comparaison, analyse par tag (≈ 3 min, plus ≈ 7 min au premier calcul des embeddings, mis en cache dans `data/embeddings/`).
- Résultats exportés dans `reports/results_cv.csv`, `reports/results_test.csv`, `reports/per_tag_test.csv` ; figures dans `reports/figures/`.
- Plan de présentation : [reports/slides_plan.md](reports/slides_plan.md).

## Structure

```
src/tagger/
├── data.py         chargement, nettoyage LaTeX, 2to3, split figé, folds
├── features.py     TF-IDF par champ, tokens AST
├── embeddings.py   embeddings BERT figés, cache disque
├── models.py       registre des modèles, tête logistique one-vs-rest
├── experiments.py  CV hors-fold, réglage de C, entraînement + prédiction du test
├── evaluate.py     PR-AUC, MF1, mF1, acc, P, R ; seuils par tag ; rapport par tag ; bootstrap
├── plots.py        graphiques (PNG + SVG)
└── cli.py          train / predict / evaluate
tests/              pytest : nettoyage, AST, métriques
```

## Tests et qualité

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
