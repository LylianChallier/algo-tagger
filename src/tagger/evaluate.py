"""Métriques multi-label, seuils par tag, rapport par tag et intervalles bootstrap."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SUBJECT_TAGS = [
    "math", "graphs", "strings", "number theory",
    "trees", "geometry", "games", "probabilities",
]  # fmt: skip


def f1_from_counts(tp: float, fp: float, fn: float) -> float:
    """F1 = 2 TP / (2 TP + FP + FN), défini à 0 si le dénominateur est nul."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def tune_thresholds(
    Y: np.ndarray, P: np.ndarray, grid: np.ndarray | None = None
) -> np.ndarray:
    """Seuil par tag maximisant le F1 sur des prédictions hors-fold."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    thresholds = np.full(Y.shape[1], 0.5)
    for k in range(Y.shape[1]):
        if Y[:, k].sum() == 0:
            continue
        scores = [
            f1_from_counts(
                tp=((P[:, k] >= t) & (Y[:, k] == 1)).sum(),
                fp=((P[:, k] >= t) & (Y[:, k] == 0)).sum(),
                fn=((P[:, k] < t) & (Y[:, k] == 1)).sum(),
            )
            for t in grid
        ]
        thresholds[k] = grid[int(np.argmax(scores))]
    return thresholds


def make_scopes(Y: np.ndarray, tags: list[str]) -> dict[str, list[int]]:
    """Périmètres de rapport : les 37 tags et le top-20 (par fréquence dans `Y`)."""
    top20 = np.argsort(-Y.sum(axis=0))[:20]
    return {"all": list(range(len(tags))), "top20": sorted(top20.tolist())}


# Ordre d'affichage des métriques
METRIC_NAMES = ["PRAUC", "MF1", "mF1", "acc", "P", "R"]


def compute_metrics(
    Y: np.ndarray, P: np.ndarray, thresholds: np.ndarray, scopes: dict[str, list[int]]
) -> dict[str, float]:
    """Les six métriques de METRIC_NAMES pour chaque périmètre, clés "<périmètre>_<métrique>".

    - PRAUC : average precision de chaque tag, moyennée (macro).
    - MF1 / mF1 : F1 macro / micro.
    - P, R : précision et rappel macro.
    - acc : accuracy multi-label au sens de Jaccard, moyenne sur les problèmes de
      |Y_i ∩ Ŷ_i| / |Y_i ∪ Ŷ_i| (vaut 1 si les deux ensembles sont vides).
    """
    pred = P >= thresholds
    out: dict[str, float] = {}
    for scope, idx in scopes.items():
        idx = [k for k in idx if Y[:, k].sum() > 0]  # un tag sans positif n'a pas de F1
        y, p, yhat = Y[:, idx] == 1, P[:, idx], pred[:, idx]
        tp = (yhat & y).sum(axis=0)
        fp = (yhat & ~y).sum(axis=0)
        fn = (~yhat & y).sum(axis=0)
        inter, union = (yhat & y).sum(axis=1), (yhat | y).sum(axis=1)
        out |= {
            f"{scope}_PRAUC": float(
                np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(len(idx))])
            ),
            f"{scope}_MF1": float(np.mean([f1_from_counts(*c) for c in zip(tp, fp, fn)])),
            f"{scope}_mF1": f1_from_counts(tp.sum(), fp.sum(), fn.sum()),
            f"{scope}_acc": float(np.mean(np.where(union > 0, inter / np.maximum(union, 1), 1.0))),
            f"{scope}_P": float(np.mean(np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0))),
            f"{scope}_R": float(np.mean(tp / (tp + fn))),
        }  # fmt: skip
    return out


def metrics_table(metrics: dict[str, float]) -> pd.DataFrame:
    """Dictionnaire de compute_metrics -> tableau (périmètre x métrique)."""
    scopes = list(dict.fromkeys(k.split("_", 1)[0] for k in metrics))
    return pd.DataFrame(
        [[metrics[f"{s}_{m}"] for m in METRIC_NAMES] for s in scopes],
        index=scopes,
        columns=METRIC_NAMES,
    )


def per_tag_report(
    Y: np.ndarray, P: np.ndarray, thresholds: np.ndarray, tags: list[str]
) -> pd.DataFrame:
    """Précision, rappel, F1, PR-AUC et support par tag."""
    pred = P >= thresholds
    rows = []
    for k, tag in enumerate(tags):
        tp = int((pred[:, k] & (Y[:, k] == 1)).sum())
        fp = int((pred[:, k] & (Y[:, k] == 0)).sum())
        fn = int((~pred[:, k] & (Y[:, k] == 1)).sum())
        rows.append({
            "tag": tag,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": f1_from_counts(tp, fp, fn),
            "pr_auc": average_precision_score(Y[:, k], P[:, k]) if Y[:, k].sum() else np.nan,
            "threshold": thresholds[k],
            "support": int(Y[:, k].sum()),
        })  # fmt: skip
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def bootstrap_ci(
    Y: np.ndarray,
    P: np.ndarray,
    thresholds: np.ndarray,
    scopes: dict[str, list[int]],
    n_boot: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Métriques et intervalle de confiance à 95 % par bootstrap sur les problèmes.

    On rééchantillonne les lignes du test avec remise ; les seuils restent
    ceux appris sur le train. Les bornes sont les quantiles 2,5 % et 97,5 %.
    """
    rng = np.random.default_rng(seed)
    point = compute_metrics(Y, P, thresholds, scopes)
    draws = [
        compute_metrics(Y[i], P[i], thresholds, scopes)
        for i in (rng.integers(0, len(Y), len(Y)) for _ in range(n_boot))
    ]
    rows = []
    for key, value in point.items():
        samples = [d[key] for d in draws]
        scope, metric = key.split("_", 1)
        rows.append({
            "scope": scope, "metric": metric, "value": value,
            "low": np.quantile(samples, 0.025), "high": np.quantile(samples, 0.975),
        })  # fmt: skip
    return pd.DataFrame(rows)
