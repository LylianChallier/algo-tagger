"""Les cinq modèles comparés : une représentation de l'exercice + une tête logistique par tag."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tagger.features import build_features

SEED = 42


@dataclass(frozen=True)
class ModelSpec:
    """Une représentation (blocs TF-IDF pondérés ou encodeur BERT figé) et le C de la LR."""

    label: str
    C: float
    blocks: dict[str, float] | None = None  # TF-IDF : bloc -> poids
    encoder: str | None = None  # BERT : nom du modèle Hugging Face, appliqué à l'énoncé

    @property
    def uses_bert(self) -> bool:
        return self.encoder is not None


# Spécifications d'entrée/sortie : textes courts et répétitifs ("The first line
# contains n"), on leur donne un poids moitié pour ne pas noyer l'énoncé.
_SPECS = {"input_spec": 0.5, "output_spec": 0.5}

# C choisi pour chaque modèle par CV 5 folds sur le train (PR-AUC macro), cf. notebook 02.
# Les embeddings denses demandent une régularisation bien plus forte que le
# TF-IDF : 768 dimensions toutes actives, standardisées, pour 4 000 exemples.
MODELS: dict[str, ModelSpec] = {
    "statement": ModelSpec("Énoncé (TF-IDF)", C=1.0, blocks={"statement": 1.0}),
    "code": ModelSpec("Code + AST (TF-IDF)", C=1.0, blocks={"code": 1.0, "ast": 1.0}),
    "statement+code": ModelSpec(
        "Énoncé + code + AST",
        C=1.0,
        blocks={"statement": 1.0, "code": 1.0, "ast": 1.0},
    ),
    "statement+code+specs": ModelSpec(
        "Énoncé + code + AST + specs",
        C=1.0,
        blocks={"statement": 1.0, "code": 1.0, "ast": 1.0, **_SPECS},
    ),
    # BERT pré-entraîné tel quel, moyenne des états cachés
    "bert": ModelSpec("Énoncé (BERT figé)", C=0.003, encoder="bert-base-uncased"),
    # encodeur de la famille BERT (MPNet) affiné par apprentissage contrastif sur
    # des paires de phrases : ses embeddings sont faits pour être comparés (Sentence-BERT)
    "sbert": ModelSpec(
        "Énoncé (Sentence-BERT figé)",
        C=0.0003,
        encoder="sentence-transformers/all-mpnet-base-v2",
    ),
}
# Modèle servi par la CLI
FINAL_MODEL = "statement+code+specs"


def logistic_head(C: float) -> OneVsRestClassifier:
    """Une LR par tag (one-vs-rest), p_k(x) = σ(w_k·x + b_k).

    class_weight="balanced" pondère les positifs du tag k par n / (2 n_k) :
    sans cela, la vraisemblance d'un tag à 1 % de positifs est maximisée en
    prédisant presque toujours 0.
    """
    return OneVsRestClassifier(
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000, random_state=SEED
        ),
        n_jobs=-1,
    )


def build_model(spec: ModelSpec, C: float | None = None) -> Pipeline:
    """Représentation -> tête logistique. `C` remplace celui de `spec` (réglage)."""
    C = spec.C if C is None else C
    if spec.uses_bert:
        # embeddings denses, d'échelles hétérogènes selon la dimension : on standardise
        return Pipeline([("scale", StandardScaler()), ("clf", logistic_head(C))])
    return Pipeline(
        [("features", build_features(spec.blocks)), ("clf", logistic_head(C))]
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
