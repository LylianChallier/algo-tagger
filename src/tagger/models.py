"""Classifieur multi-label : une régression logistique par tag."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from tagger.features import build_features

SEED = 42
PARAMS_PATH = Path(__file__).resolve().parents[2] / "configs" / "logreg.json"
DEFAULT_PARAMS = {"C": 4.0, "class_weight": "balanced", "max_iter": 2000}


def save_params(params: dict, path: Path = PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2))


def load_params(path: Path = PARAMS_PATH) -> dict:
    """Paramètres de la LR ; valeurs par défaut si le fichier n'existe pas encore."""
    return json.loads(path.read_text()) if path.exists() else dict(DEFAULT_PARAMS)


def make_logreg(params: dict) -> OneVsRestClassifier:
    """Une LR par tag (one-vs-rest).

    class_weight="balanced" pondère chaque classe par n / (2 n_k) : sans cela,
    les tags rares sont écrasés par les négatifs.
    """
    return OneVsRestClassifier(
        LogisticRegression(random_state=SEED, **params), n_jobs=-1
    )


def build_model(
    weights: dict[str, float] | None = None,
    use_difficulty: bool = False,
    params: dict | None = None,
) -> Pipeline:
    """Features -> LR one-vs-rest."""
    params = params if params is not None else load_params()
    return Pipeline(
        [
            ("features", build_features(weights, use_difficulty)),
            ("clf", make_logreg(params)),
        ]
    )


def top_tokens(
    model: Pipeline, tags: list[str], tag: str, k: int = 10
) -> list[tuple[str, float]]:
    """Les k features au plus gros coefficient positif dans la LR du tag."""
    estimator = model.named_steps["clf"].estimators_[tags.index(tag)]
    if not hasattr(estimator, "coef_"):  # tag sans positif : prédicteur constant
        return []
    names = model.named_steps["features"].get_feature_names_out()
    coef = estimator.coef_[0]
    return [(names[i], float(coef[i])) for i in np.argsort(-coef)[:k]]
