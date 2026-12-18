# Tagging Codeforces Problems: the Statement Tells the Topic, the Code Tells the Method

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/LylianChallier/algo-tagger/actions/workflows/ci.yml/badge.svg)](https://github.com/LylianChallier/algo-tagger/actions/workflows/ci.yml)
[![uv](https://img.shields.io/badge/deps-uv-6E56CF)](https://docs.astral.sh/uv/)
[![ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)

Take-home technical test, 2026.
Author: Lylian Challier.

**TL;DR**
- **Task**: predict the 37 algorithm tags of a Codeforces problem from its statement, I/O specs and one Python solution.
- **Idea**: fuse TF-IDF of the statement and specs with AST tokens of the solution, under one logistic regression per tag.
- **Result**: macro PR-AUC 0.405 on the 37 tags and macro F1 0.532 on the top-20, on a frozen test set of 1,015 problems.

## 1. The task

Predict the algorithm tags (`greedy`, `dp`, `graphs`, ...) of a Codeforces problem from its statement, its input/output specifications and one accepted Python solution. The task is multi-label (2.8 tags per problem on average) and highly imbalanced: `greedy` appears in 35 % of the problems, `schedules` in 0.1 %.

## 2. What the literature does

- **Lobanov, Bogomolov, Golubev, Mirzayanov, Bryksin (2023)**, *Predicting Tags For Programming Tasks by Combining Textual And Source Code Data*, JetBrains Research, [arXiv 2301.04597](https://arxiv.org/abs/2301.04597). Uses the statement plus hundreds of C++ solutions per problem: fine-tuned BERT on the statement, a gated graph neural network (GGNN) on the solutions, then an ensemble of the two.
- **Kim, Cho, Na (2024)**, *Predicting the Algorithm Tags and Difficulty for Competitive Programming Problems*, [arXiv 2310.05791](https://arxiv.org/abs/2310.05791). Uses the statement only, on the top-20 tags, and compares fine-tuned BigBird with XGBoost.
- **Data**: a subset of xCodeEval (Khan et al. 2023, *xCodeEval: A Large Scale Multilingual Multitask Benchmark for Code Understanding, Generation, Translation and Retrieval*, [arXiv 2303.03004](https://arxiv.org/abs/2303.03004)).

## 3. The constraint that shapes the method

Each problem comes with **one** Python solution, against hundreds of C++ solutions per problem in Lobanov et al. With 5k problems and a single program each, a graph network has too little to learn from. Instead, the AST is summarised as tokens (`For>For` for nested loops, `CALL_heappush`, `MOD_OP`, `RECURSIVE_FN`) and fed to TF-IDF like ordinary words.

Every model shares the same head: one logistic regression per tag (one-vs-rest, `class_weight="balanced"`), with a per-tag decision threshold tuned on out-of-fold probabilities to maximise F1. Only the input changes between rows, so any difference comes from the representation.

## 4. Adding sources one by one

| # | Model | Representation |
|---|---|---|
| 1 | `statement` | TF-IDF of the statement (word uni- and bigrams) |
| 2 | `code` | TF-IDF of the code identifiers + TF-IDF of the AST tokens |
| 3 | `statement+code` | 1 + 2 concatenated |
| 4 | `statement+code+specs` | 3 + TF-IDF of the input/output specs (**retained**) |
| 5 | `bert`, `sbert` | frozen embeddings of the statement: `bert-base-uncased`, Sentence-BERT `all-mpnet-base-v2` |

Results on the frozen test set (1,015 problems):

| Model | PR-AUC 37 | MF1 37 | mF1 37 | acc 37 | P 37 | R 37 | PR-AUC top-20 | MF1 top-20 | mF1 top-20 | acc top-20 | P top-20 | R top-20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `statement` | 0.318 | 0.336 | 0.411 | 0.269 | 0.304 | 0.467 | 0.421 | 0.445 | 0.445 | 0.298 | 0.389 | 0.578 |
| `code` | 0.294 | 0.291 | 0.455 | 0.315 | 0.263 | 0.360 | 0.445 | 0.454 | 0.483 | 0.339 | 0.395 | 0.553 |
| `statement+code` | 0.387 | 0.385 | 0.512 | 0.367 | 0.357 | 0.455 | 0.522 | 0.523 | 0.526 | 0.378 | 0.480 | 0.597 |
| **`statement+code+specs`** | **0.405** | **0.406** | **0.525** | **0.379** | **0.397** | 0.458 | **0.539** | **0.532** | **0.536** | **0.388** | **0.500** | **0.599** |
| `bert` | 0.272 | 0.291 | 0.385 | 0.250 | 0.245 | 0.419 | 0.361 | 0.402 | 0.413 | 0.272 | 0.334 | 0.568 |
| `sbert` | 0.317 | 0.330 | 0.396 | 0.258 | 0.292 | 0.496 | 0.420 | 0.447 | 0.452 | 0.308 | 0.390 | 0.572 |

Macro PR-AUC, macro F1 (MF1), micro F1 (mF1), Jaccard accuracy, macro precision and recall; on the 37 tags and on the 20 most frequent tags of the training set. C and the thresholds are tuned by 5-fold cross-validation on the training set; the test set is used only for the final measure. Bootstrap confidence intervals are in notebook 02.

- **Fusing statement and code is the only net gain**: +0.07 macro PR-AUC over the best single source (0.387 vs 0.318).
- **Frozen BERT brings nothing over statement TF-IDF**: 0.272 (BERT) and 0.317 (Sentence-BERT) vs 0.318, and the per-tag PR-AUC of TF-IDF and Sentence-BERT are correlated at 0.98.
- **Specs add a small, consistent gain**: +0.018 macro PR-AUC on the 37 tags, and all twelve metrics improve.

![Model comparison](reports/figures/comparaison_modeles.png)

## 5. Why, per tag

![Per-tag PR-AUC by model](reports/figures/pr_auc_par_tag_modele.png)

The statement wins on *topic* tags (`games`, `probabilities`, `geometry`, `trees`): the topic is written in the text. The code wins on *method* tags (`dp`, `binary search`, `sortings`, `dsu`): the method is visible in the program, rarely in the story. The per-tag PR-AUC of the statement and code models are correlated at only 0.71, so the two sources are complementary, which is why their fusion pays off.

## 6. What still fails, and why

- **Rare tags**: below 10 test positives, neither the model nor its score is reliable (F1 follows the support, Spearman ≈ 0.68).
- **No lexical signal**: `brute force` and `implementation` describe the kind of work, not a word or a construct.
- **Solvable by another method than the given solution**: `two pointers`, `ternary search`; the provided solution may not use them.
- **Inconsistent labels**: only 38 % of `trees` problems are also tagged `graphs`.

## 7. Order of magnitude vs the literature

| Paper | Scope | Model | PR-AUC | Macro F1 |
|---|---|---|---|---|
| Lobanov et al. 2023 | 30 tags, statement | fine-tuned BERT | 0.273 | 0.308 |
| Lobanov et al. 2023 | 30 tags, statement + hundreds of C++ solutions | BERT + GGNN | 0.542 | 0.532 |
| Kim et al. 2024 | top-20, statement | XGBoost / fine-tuned BigBird | – | 0.431 / 0.428 |

Different problems, different tags, and a chronological split in Lobanov et al.: these numbers give an order of magnitude, not a ranking. With a single Python solution and a linear model, the retained model is in the same range as published fine-tuned transformers.

## Install

```bash
git clone https://github.com/LylianChallier/algo-tagger.git
cd algo-tagger
uv sync                 # add --group dev for tests, lint and notebooks
```

`sentence-transformers` (and thus PyTorch) is only needed for the BERT baselines; the CLI does not load it.

## Data

The dataset is not redistributed here. Place the problems in `code_classification_dataset/`, one JSON file per problem:

```
code_classification_dataset/
├── sample_0.json
├── sample_1.json
└── ...                 # 4,982 problems
```

Fields used: `src_uid` (identifier), `prob_desc_description`, `prob_desc_input_spec`, `prob_desc_output_spec`, `source_code`, `tags`.

The samples are a subset of the public **xCodeEval** benchmark (Khan et al., 2023, [arXiv 2303.03004](https://arxiv.org/abs/2303.03004), [Hugging Face](https://huggingface.co/datasets/NTU-NLP-sg/xCodeEval)): tag-classification task, Python solutions, with the same fields (`src_uid`, `prob_desc_*`, `source_code`, `tags`, `exec_outcome`). xCodeEval is released under CC BY 4.0, as stated on its dataset card.

## CLI

The CLI serves the retained model (`statement+code+specs`). A test set is a text file with one identifier per line (`src_uid` or file name `sample_<i>.json`); the default is the frozen test set `data/splits/test_ids.txt`.

```bash
uv run tagger train                                   # ~20 s: trains on everything outside the test set
uv run tagger predict problem.json                    # predicted tags and probabilities for one problem
uv run tagger evaluate code_classification_dataset    # frozen test set: 6 metrics x (37 tags, top-20) + per-tag report
```

With another test set:

```bash
uv run tagger train --test-ids my_test.txt
uv run tagger evaluate code_classification_dataset my_test.txt --predictions reports/predictions.csv
```

`--predictions` writes a CSV (true tags, predicted tags, probability of each tag). `evaluate` warns if some evaluated problems were used for training; `--all` evaluates the whole folder. Measured: `predict` ≈ 1 s, `evaluate` on the 1,015 test problems ≈ 4 s.

## Reproduce

The notebooks and code comments are in French.

- [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb): paper review, exploration, tag under-representation.
- [notebooks/02_modeles.ipynb](notebooks/02_modeles.ipynb): tuning of C, the five models, comparison, per-tag analysis (≈ 3 min, plus ≈ 7 min the first time the embeddings are computed, then cached in `data/embeddings/`).
- Results are exported to `reports/results_cv.csv`, `reports/results_test.csv`, `reports/per_tag_test.csv`; figures to `reports/figures/`.

## Structure

```
src/tagger/
├── data.py         loading, LaTeX cleaning, 2to3, frozen split, folds
├── features.py     TF-IDF per field, AST tokens
├── embeddings.py   frozen BERT embeddings, disk cache
├── models.py       model registry, one-vs-rest logistic head
├── experiments.py  out-of-fold CV, tuning of C, training + test prediction
├── evaluate.py     PR-AUC, MF1, mF1, acc, P, R; per-tag thresholds; per-tag report; bootstrap
├── plots.py        figures (PNG + SVG)
└── cli.py          train / predict / evaluate
data/splits/        frozen test set identifiers
reports/            figures and result CSVs
tests/              pytest: cleaning, AST tokens, metrics
```

## Checks

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

The CI runs the lint and the tests on a clean clone, without the dataset.
