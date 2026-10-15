"""Entraînement complet : seuils hors-fold, ajustement sur tout le train, prédiction du test."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from tagger.data import cv_folds
from tagger.evaluate import tune_thresholds
from tagger.experiments import oof_predict
from tagger.models import build_model
from tagger.stacking import fit_predict_stacking


@dataclass
class FitResult:
    P_test: np.ndarray  # probabilités sur le test
    thresholds: np.ndarray  # un seuil par tag, appris sur le train
    P_oof: np.ndarray  # probabilités hors-fold sur le train
    model: Pipeline | None  # None pour le stacking


def fit_predict(
    train: pd.DataFrame,
    Y_train: np.ndarray,
    test: pd.DataFrame,
    config: dict,
    n_splits: int = 5,
    stacking: bool = False,
) -> FitResult:
    """Régression logistique (ou stacking) : seuils sur le hors-fold, puis prédiction du test."""
    folds = list(cv_folds(Y_train, n_splits))
    if stacking:
        P_test, thresholds, P_oof = fit_predict_stacking(train, Y_train, test, folds)
        return FitResult(P_test, thresholds, P_oof, None)
    P_oof = oof_predict(train, Y_train, folds, **config)
    model = build_model(**config).fit(train, Y_train)
    return FitResult(
        model.predict_proba(test), tune_thresholds(Y_train, P_oof), P_oof, model
    )
