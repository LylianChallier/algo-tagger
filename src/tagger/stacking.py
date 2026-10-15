"""Méta-modèle : exploite les corrélations entre tags via les probabilités hors-fold."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from tagger.data import cv_folds
from tagger.evaluate import (
    HISTORY_PATH,
    compute_metrics,
    load_history,
    log_run,
    make_scopes,
    tune_thresholds,
)
from tagger.experiments import EXPERIMENTS, oof_predict, run_experiment
from tagger.models import build_model, load_params, make_logreg

# Modèles de niveau 1 : texte seul, code seul, et le modèle complet
BASE_MODELS: dict[str, dict] = {
    "text": {"weights": {"statement": 1.0}},
    "code": {"weights": {"code": 1.0, "ast": 1.0}},
    "all": {
        "weights": {"statement": 1.0, "code": 1.0, "ast": 1.0},
        "use_difficulty": True,
    },
}


def level1_oof(df: pd.DataFrame, Y: np.ndarray, folds: list) -> dict[str, np.ndarray]:
    """Probabilités hors-fold (n, 37) de chaque modèle de niveau 1."""
    return {name: oof_predict(df, Y, folds, **kw) for name, kw in BASE_MODELS.items()}


def meta_features(
    probas: dict[str, np.ndarray], df: pd.DataFrame, imputer: SimpleImputer
) -> np.ndarray:
    """Concatène les probabilités des modèles (3 x 37) et la difficulté imputée.

    Le méta-modèle voit ainsi la probabilité de *tous* les tags pour prédire
    chacun d'eux : c'est là que passent les corrélations (trees -> graphs).
    """
    diff = imputer.transform(df[["difficulty"]])
    diff = (
        diff - 1500
    ) / 800  # mise à l'échelle grossière ; les P sont déjà dans [0, 1]
    return np.hstack([*probas.values(), diff])


def run_stacking(
    df: pd.DataFrame,
    Y: np.ndarray,
    tags: list[str],
    n_splits: int = 5,
    meta_params: dict | None = None,
    path=HISTORY_PATH,
    name: str = "stacking",
) -> tuple[dict, np.ndarray, np.ndarray]:
    """CV complète du stacking. Renvoie (métriques, P_oof_meta, seuils).

    Les probas de niveau 1 sont hors-fold. Le méta-modèle est ensuite évalué
    lui aussi en CV sur ces probas (légère fuite résiduelle classique du
    stacking : un modèle de niveau 1 a vu des lignes du fold de validation du
    méta-modèle).
    """
    folds = list(cv_folds(Y, n_splits))
    probas = level1_oof(df, Y, folds)
    imputer = SimpleImputer(strategy="median").fit(df[["difficulty"]])
    X = meta_features(probas, df, imputer)
    params = meta_params or {**load_params(), "C": 0.1}

    P = np.zeros(Y.shape)
    for tr, va in folds:
        meta = make_logreg(params).fit(X[tr], Y[tr])
        P[va] = meta.predict_proba(X[va])
    thresholds = tune_thresholds(Y, P)
    metrics = compute_metrics(Y, P, thresholds, make_scopes(Y, tags))
    log_run(name, metrics, {"n_splits": n_splits}, path)
    return metrics, P, thresholds


def run_all(
    df: pd.DataFrame,
    Y: np.ndarray,
    tags: list[str],
    n_splits: int = 5,
    path=HISTORY_PATH,
) -> pd.DataFrame:
    """Rejoue tout (expériences + stacking) en repartant d'un historique vide."""
    path.unlink(missing_ok=True)
    for name in EXPERIMENTS:
        run_experiment(name, df, Y, tags, n_splits, path)
    run_stacking(df, Y, tags, n_splits, path=path)
    return load_history(path)


def fit_predict_stacking(
    train: pd.DataFrame,
    Y_train: np.ndarray,
    test: pd.DataFrame,
    folds: list,
    meta_params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stacking entraîné sur train, appliqué à test. Renvoie (P_test, seuils, P_oof_meta).

    Le niveau 1 est ajusté sur tout le train pour prédire le test ; le
    méta-modèle apprend sur les probabilités hors-fold du train.
    """
    params = meta_params or {**load_params(), "C": 0.1}
    imputer = SimpleImputer(strategy="median").fit(train[["difficulty"]])
    X_train = meta_features(level1_oof(train, Y_train, folds), train, imputer)
    level1_test = {
        name: build_model(**kw).fit(train, Y_train).predict_proba(test)
        for name, kw in BASE_MODELS.items()
    }
    X_test = meta_features(level1_test, test, imputer)

    P_oof = np.zeros(Y_train.shape)
    for tr, va in folds:
        P_oof[va] = (
            make_logreg(params).fit(X_train[tr], Y_train[tr]).predict_proba(X_train[va])
        )
    thresholds = tune_thresholds(Y_train, P_oof)
    P_test = make_logreg(params).fit(X_train, Y_train).predict_proba(X_test)
    return P_test, thresholds, P_oof
