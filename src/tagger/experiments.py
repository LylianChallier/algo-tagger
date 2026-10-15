"""Expériences successives (ajout progressif de features) et leur historique."""

import numpy as np
import pandas as pd

from tagger.data import cv_folds
from tagger.evaluate import (
    HISTORY_PATH,
    compute_metrics,
    log_run,
    make_scopes,
    tune_thresholds,
)
from tagger.models import build_model

_CODE_BASE = {"statement": 1.0, "code": 1.0, "ast": 1.0}
# spécifications d'entrée/sortie et notes : texte plus court et plus répétitif, poids réduit
_SPECS = {**_CODE_BASE, "input_spec": 0.5, "output_spec": 0.5, "notes": 0.5}
_CONSTRAINTS = {**_SPECS, "constraints": 0.5}


def make_config(
    specs: bool = True, constraints: bool = False, difficulty: bool = True
) -> dict:
    """Configuration de features : énoncé + code + AST, plus des blocs optionnels."""
    weights = dict(_CODE_BASE)
    if specs:
        weights |= {k: v for k, v in _SPECS.items() if k not in _CODE_BASE}
    if constraints:
        weights["constraints"] = _CONSTRAINTS["constraints"]
    return {"weights": weights, "use_difficulty": difficulty}


# Chaque ligne ajoute une source de features à la précédente.
EXPERIMENTS: dict[str, dict] = {
    "statement": {"weights": {"statement": 1.0}, "use_difficulty": False},
    "+code": {"weights": {"statement": 1.0, "code": 1.0}, "use_difficulty": False},
    "+ast": {
        "weights": {"statement": 1.0, "code": 1.0, "ast": 1.0},
        "use_difficulty": False,
    },
    "+difficulty": {"weights": _CODE_BASE, "use_difficulty": True},
    "+specs": {"weights": _SPECS, "use_difficulty": True},
    "+constraints": {"weights": _CONSTRAINTS, "use_difficulty": True},
}


def oof_predict(
    df: pd.DataFrame, Y: np.ndarray, folds: list, **model_kwargs
) -> np.ndarray:
    """Probabilités hors-fold : chaque ligne est prédite par un modèle qui ne l'a pas vue."""
    P = np.zeros(Y.shape, dtype=float)
    for tr, va in folds:
        model = build_model(**model_kwargs).fit(df.iloc[tr], Y[tr])
        P[va] = model.predict_proba(df.iloc[va])
    return P


def evaluate_oof(
    name: str,
    Y: np.ndarray,
    P: np.ndarray,
    tags: list[str],
    n_splits: int,
    path=HISTORY_PATH,
) -> tuple[dict, np.ndarray]:
    """Seuils par tag + métriques sur les prédictions hors-fold, puis log dans l'historique.

    Les seuils sont réglés sur ces mêmes prédictions : MF1 et mF1 sont donc un
    peu optimistes. La PR-AUC, indépendante du seuil, ne l'est pas.
    """
    thresholds = tune_thresholds(Y, P)
    metrics = compute_metrics(Y, P, thresholds, make_scopes(Y, tags))
    log_run(name, metrics, {"n_splits": n_splits}, path)
    return metrics, thresholds


def run_experiment(
    name: str,
    df: pd.DataFrame,
    Y: np.ndarray,
    tags: list[str],
    n_splits: int = 5,
    path=HISTORY_PATH,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Lance une expérience de EXPERIMENTS en CV. Renvoie (métriques, P_oof, seuils)."""
    folds = list(cv_folds(Y, n_splits))
    P = oof_predict(df, Y, folds, **EXPERIMENTS[name])
    metrics, thresholds = evaluate_oof(name, Y, P, tags, n_splits, path)
    return metrics, P, thresholds
