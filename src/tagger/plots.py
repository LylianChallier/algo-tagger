"""Graphiques du notebook : palette commune, sauvegarde PNG + SVG."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve

from tagger.evaluate import SUBJECT_TAGS
from tagger.models import top_tokens

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"
BASE, ACCENT, GREY = "#2E6F95", "#D1603D", "#9AA5B1"
METRICS = {"MF1": "MF1 (macro)", "mF1": "mF1 (micro)", "PRAUC": "PR-AUC (macro)"}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    """Enregistre en PNG haute résolution et en SVG dans reports/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")


def plot_f1_by_tag(report: pd.DataFrame) -> plt.Figure:
    """F1 par tag, trié, support affiché ; les tags du sujet en couleur d'accent."""
    r = report.sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(
        r["tag"],
        r["f1"],
        color=[ACCENT if t in SUBJECT_TAGS else BASE for t in r["tag"]],
    )
    for y, (f1, n) in enumerate(zip(r["f1"], r["support"])):
        ax.text(f1 + 0.01, y, f"n={n}", va="center", fontsize=7, color="#444")
    ax.set_xlabel("F1 sur le test")
    ax.set_title("F1 par tag (orange : tags du sujet)")
    ax.set_xlim(0, 1)
    return fig


def plot_f1_vs_support(report: pd.DataFrame) -> plt.Figure:
    """F1 en fonction du support (log) : les tags rares sont instables."""
    fig, ax = plt.subplots(figsize=(7, 5))
    is_subject = report["tag"].isin(SUBJECT_TAGS)
    ax.scatter(
        report["support"], report["f1"], c=np.where(is_subject, ACCENT, BASE), s=45
    )
    for _, row in report[is_subject].iterrows():
        ax.annotate(
            row["tag"],
            (row["support"], row["f1"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Support dans le test (échelle log)")
    ax.set_ylabel("F1")
    ax.set_title("F1 en fonction du support")
    return fig


def plot_pr_curves(Y: np.ndarray, P: np.ndarray, tags: list[str]) -> plt.Figure:
    """Courbes précision-rappel des 8 tags du sujet ; pointillé = prévalence (aléatoire)."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    for ax, tag in zip(axes.ravel(), SUBJECT_TAGS):
        k = tags.index(tag)
        precision, recall, _ = precision_recall_curve(Y[:, k], P[:, k])
        ax.plot(recall, precision, color=BASE, lw=2)
        ax.axhline(Y[:, k].mean(), color=GREY, ls="--", lw=1)
        ap = average_precision_score(Y[:, k], P[:, k])
        ax.set_title(f"{tag}  (AP={ap:.2f})", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Rappel")
    for ax in axes[:, 0]:
        ax.set_ylabel("Précision")
    fig.suptitle("Courbes précision-rappel des 8 tags du sujet", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_comparison(history: pd.DataFrame, names: list[str]) -> plt.Figure:
    """MF1, mF1 et PR-AUC (37 tags, CV) pour une sélection de modèles."""
    rows = (
        history[history["name"].isin(names)]
        .drop_duplicates("name", keep="last")
        .set_index("name")
        .loc[names]
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [rows.loc[name, f"all_{m}"] for m in METRICS]
        ax.bar(np.arange(3) + i * width, vals, width, label=name)
    ax.set_xticks(np.arange(3) + width * (len(names) - 1) / 2, list(METRICS.values()))
    ax.set_ylabel("Score (CV hors-fold, 37 tags)")
    ax.set_title("Comparaison des modèles")
    ax.legend(frameon=False)
    return fig


def plot_ablation(history: pd.DataFrame, names: list[str]) -> plt.Figure:
    """MF1 après chaque ajout de features, sur les 3 périmètres."""
    rows = (
        history[history["name"].isin(names)]
        .drop_duplicates("name", keep="last")
        .set_index("name")
        .loc[names]
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for scope, label in {
        "all": "37 tags",
        "top20": "top-20",
        "subject": "8 tags du sujet",
    }.items():
        ax.plot(names, rows[f"{scope}_MF1"], marker="o", lw=2, label=label)
    ax.set_ylabel("MF1 (CV hors-fold)")
    ax.set_title("Ablation : ajout successif de sources de features")
    ax.legend(frameon=False)
    return fig


def plot_top_tokens(model, tags: list[str], k: int = 8) -> plt.Figure:
    """Features les plus discriminantes (coefficients de la LR) des 8 tags du sujet."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, tag in zip(axes.ravel(), SUBJECT_TAGS):
        tokens = top_tokens(model, tags, tag, k)[::-1]
        ax.barh(
            [t.split("__", 1)[-1] + f" [{t.split('__')[0][:3]}]" for t, _ in tokens],
            [c for _, c in tokens],
            color=BASE,
        )
        ax.set_title(tag, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(
        "Features les plus discriminantes par tag (coefficient LR ; [sta] énoncé, [inp]/[out] specs, [cod] code, [ast] AST)",
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_literature(ours: dict[str, float], literature: dict[str, float]) -> plt.Figure:
    """MF1 top-20 : nos modèles face aux résultats publiés (données différentes)."""
    items = {**literature, **ours}
    names = sorted(items, key=items.get)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(
        names,
        [items[n] for n in names],
        color=[ACCENT if n in ours else GREY for n in names],
    )
    for y, n in enumerate(names):
        ax.text(items[n] + 0.005, y, f"{items[n]:.3f}", va="center", fontsize=8)
    ax.set_xlabel("MF1 sur le top-20")
    ax.set_title("Repères de la littérature (données et splits différents)")
    ax.set_xlim(0, max(items.values()) + 0.08)
    return fig


# ---------- Exploration des données ----------


def _tag_counts(df: pd.DataFrame) -> pd.Series:
    return df["tags"].explode().dropna().value_counts()


def plot_tag_distribution(df: pd.DataFrame) -> plt.Figure:
    """Fréquence des tags (échelle log), les 8 tags du sujet en évidence."""
    counts = _tag_counts(df).sort_values()
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(
        counts.index,
        counts.values,
        color=[ACCENT if t in SUBJECT_TAGS else BASE for t in counts.index],
    )
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de problèmes (échelle log)")
    ax.set_title("Distribution des tags (orange : tags du sujet)")
    return fig


def plot_n_tags(df: pd.DataFrame) -> plt.Figure:
    """Nombre de tags par problème."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=df["tags"].str.len(), color=BASE, ax=ax)
    ax.set_xlabel("Nombre de tags")
    ax.set_ylabel("Nombre de problèmes")
    ax.set_title("Nombre de tags par problème")
    return fig


def plot_cooccurrence(df: pd.DataFrame, top: int = 20) -> plt.Figure:
    """Heatmap de P(B | A) sur les `top` tags les plus fréquents."""
    names = list(_tag_counts(df).index[:top])
    Y = np.array([[t in tags for t in names] for tags in df["tags"]], dtype=int)
    co = Y.T @ Y
    cond = pd.DataFrame(co / np.diag(co)[:, None], index=names, columns=names)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cond,
        cmap="Blues",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6},
        ax=ax,
    )
    ax.set_xlabel("B")
    ax.set_ylabel("A")
    ax.set_title(f"Co-occurrence des tags : P(B | A), top-{top}")
    return fig


def plot_difficulty_by_tag(df: pd.DataFrame) -> plt.Figure:
    """Boxplot de la difficulté pour chaque tag du sujet."""
    d = df.explode("tags").reset_index(drop=True)
    d = d[d["tags"].isin(SUBJECT_TAGS)]
    order = d.groupby("tags")["difficulty"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(
        data=d, y="tags", x="difficulty", order=order, color=ACCENT, fliersize=2, ax=ax
    )
    ax.set_xlabel("Difficulté Codeforces")
    ax.set_ylabel("")
    ax.set_title("Difficulté par tag (8 tags du sujet)")
    return fig


def plot_lengths(df: pd.DataFrame) -> plt.Figure:
    """Longueur (log10 du nombre de caractères) des énoncés et du code."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, label, color in (
        ("statement", "énoncé", BASE),
        ("source_code_raw", "code", ACCENT),
    ):
        sns.histplot(
            np.log10(df[col].fillna("").str.len() + 1),
            bins=40,
            color=color,
            alpha=0.6,
            label=label,
            ax=ax,
        )
    ax.set_xlabel("log10(nombre de caractères)")
    ax.set_ylabel("Nombre de problèmes")
    ax.set_title("Longueur des énoncés et du code")
    ax.legend(frameon=False)
    return fig


def plot_python_versions(df: pd.DataFrame) -> plt.Figure:
    """Répartition par langage et part de Python 2."""
    counts = df["lang"].value_counts()
    py2 = df["lang"].str.contains("2").mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        counts.index,
        counts.values,
        color=[ACCENT if "2" in n else BASE for n in counts.index],
    )
    ax.set_ylabel("Nombre de problèmes")
    ax.set_title(f"Langages des solutions ({py2:.0%} de Python 2)")
    ax.tick_params(axis="x", rotation=20)
    return fig
