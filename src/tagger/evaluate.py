"""Métriques, seuils par tag et historique des expériences."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HISTORY_PATH = Path(__file__).resolve().parents[2] / "reports" / "metrics_history.jsonl"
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
    """Périmètres de rapport : 37 tags, top-20 (par fréquence), 8 tags du sujet."""
    top20 = np.argsort(-Y.sum(axis=0))[:20]
    return {
        "all": list(range(len(tags))),
        "top20": sorted(top20.tolist()),
        "subject": [tags.index(t) for t in SUBJECT_TAGS],
    }


def compute_metrics(
    Y: np.ndarray, P: np.ndarray, thresholds: np.ndarray, scopes: dict[str, list[int]]
) -> dict[str, float]:
    """MF1, mF1 (micro) et PR-AUC macro pour chaque périmètre."""
    pred = P >= thresholds
    out: dict[str, float] = {}
    for scope, idx in scopes.items():
        idx = [k for k in idx if Y[:, k].sum() > 0]  # un tag sans positif n'a pas de F1
        y, p, yhat = Y[:, idx], P[:, idx], pred[:, idx]
        tp = (yhat & (y == 1)).sum(axis=0)
        fp = (yhat & (y == 0)).sum(axis=0)
        fn = (~yhat & (y == 1)).sum(axis=0)
        out[f"{scope}_MF1"] = float(
            np.mean([f1_from_counts(*c) for c in zip(tp, fp, fn)])
        )
        out[f"{scope}_mF1"] = f1_from_counts(tp.sum(), fp.sum(), fn.sum())
        out[f"{scope}_PRAUC"] = float(
            np.mean(
                [average_precision_score(y[:, j], p[:, j]) for j in range(len(idx))]
            )
        )
    return out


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


def log_run(
    name: str, metrics: dict, info: dict | None = None, path: Path = HISTORY_PATH
) -> None:
    """Ajoute une ligne à l'historique (JSON lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "name": name,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **(info or {}),
        **metrics,
    }
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    """Historique sous forme de DataFrame (vide si aucune expérience n'a tourné)."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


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
