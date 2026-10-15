"""Classifieur multi-label : une régression logistique par tag."""

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from tagger.features import build_features

SEED = 42


def build_model(
    weights: dict[str, float] | None = None,
    use_difficulty: bool = False,
    C: float = 4.0,
) -> Pipeline:
    """Features -> LR one-vs-rest.

    class_weight="balanced" réévalue chaque classe par n / (2 * n_k) : sans cela,
    les tags rares sont écrasés par les négatifs.
    """
    clf = OneVsRestClassifier(
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000, random_state=SEED
        ),
        n_jobs=-1,
    )
    return Pipeline(
        [("features", build_features(weights, use_difficulty)), ("clf", clf)]
    )
