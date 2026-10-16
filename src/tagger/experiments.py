"""Protocole commun aux cinq modèles : CV sur le train, seuils hors-fold, mesure sur le test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from tagger.embeddings import cached_encode
from tagger.evaluate import compute_metrics, make_scopes, tune_thresholds
from tagger.models import ModelSpec, build_model

# Entrée d'un modèle : DataFrame (TF-IDF) ou matrice d'embeddings (BERT)
Inputs = pd.DataFrame | np.ndarray


def _rows(X: Inputs, idx: np.ndarray) -> Inputs:
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def split_inputs(
    spec: ModelSpec, data: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray
) -> tuple[Inputs, Inputs]:
    """Entrées (train, test) du modèle : le DataFrame pour un TF-IDF, les embeddings pour BERT."""
    if spec.uses_bert:
        E = cached_encode(data["statement"].tolist(), spec.encoder)
        return E[train_idx], E[test_idx]
    return (
        data.iloc[train_idx].reset_index(drop=True),
        data.iloc[test_idx].reset_index(drop=True),
    )


def cross_val_proba(
    spec: ModelSpec, X: Inputs, Y: np.ndarray, folds: list, C: float | None = None
) -> np.ndarray:
    """Probabilités hors-fold : chaque ligne est prédite par un modèle qui ne l'a pas vue."""
    P = np.zeros(Y.shape, dtype=float)
    for tr, va in folds:
        model = build_model(spec, C).fit(_rows(X, tr), Y[tr])
        P[va] = model.predict_proba(_rows(X, va))
    return P


def tune_C(
    spec: ModelSpec, X: Inputs, Y: np.ndarray, folds: list, grid: list[float]
) -> pd.Series:
    """PR-AUC macro hors-fold (37 tags) pour chaque C de la grille.

    On règle C sur la PR-AUC plutôt que sur le F1 : elle ne dépend pas des
    seuils, qui seraient sinon réglés et évalués sur les mêmes prédictions.
    """
    scopes = {"all": list(range(Y.shape[1]))}
    scores = {}
    for C in grid:
        P = cross_val_proba(spec, X, Y, folds, C)
        scores[C] = compute_metrics(Y, P, np.full(Y.shape[1], 0.5), scopes)["all_PRAUC"]
    return pd.Series(scores, name="PR-AUC").rename_axis("C")


@dataclass
class FitResult:
    P_oof: np.ndarray  # probabilités hors-fold sur le train
    thresholds: np.ndarray  # un seuil par tag, réglé sur P_oof
    model: Pipeline  # ajusté sur tout le train
    P_test: np.ndarray  # probabilités sur le test


def fit_predict(
    spec: ModelSpec, X_train: Inputs, Y_train: np.ndarray, X_test: Inputs, folds: list
) -> FitResult:
    """Seuils réglés hors-fold sur le train, puis modèle ajusté sur tout le train et appliqué au test.

    Le test ne sert à aucun choix : ni C, ni seuils.
    """
    P_oof = cross_val_proba(spec, X_train, Y_train, folds)
    model = build_model(spec).fit(X_train, Y_train)
    return FitResult(
        P_oof, tune_thresholds(Y_train, P_oof), model, model.predict_proba(X_test)
    )


def cv_metrics(result: FitResult, Y_train: np.ndarray, tags: list[str]) -> dict:
    """Métriques hors-fold du train.

    Les seuils sont réglés sur ces mêmes prédictions : MF1, mF1, acc, P et R
    sont donc un peu optimistes ; la PR-AUC, indépendante du seuil, ne l'est pas.
    """
    return compute_metrics(
        Y_train, result.P_oof, result.thresholds, make_scopes(Y_train, tags)
    )
