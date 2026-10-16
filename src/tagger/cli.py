"""CLI : tagger train | predict | evaluate."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from tagger.data import (
    DATA_DIR,
    SPLIT_PATH,
    binarize_tags,
    cv_folds,
    frame_from_records,
    read_ids,
    read_records,
    split_train_test,
)
from tagger.evaluate import (
    compute_metrics,
    make_scopes,
    metrics_table,
    per_tag_report,
    tune_thresholds,
)
from tagger.experiments import cross_val_proba
from tagger.features import add_code_columns
from tagger.models import FINAL_MODEL, MODELS, build_model

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "tagger.joblib"

app = typer.Typer(
    add_completion=False, help="Prédiction des tags d'exercices Codeforces."
)
console = Console()


def _load_bundle(path: Path) -> dict:
    if not path.exists():
        console.print(
            f"[red]Modèle introuvable : {path}. Lancer `tagger train` d'abord.[/red]"
        )
        raise typer.Exit(1)
    return joblib.load(path)


def _predict(bundle: dict, records: list[dict]) -> tuple:
    """Probabilités et tags prédits (seuils par tag) pour une liste de problèmes."""
    df = add_code_columns(frame_from_records(records))
    P = bundle["model"].predict_proba(df)
    return df, P, P >= bundle["thresholds"]


TEST_IDS_HELP = (
    "Fichier listant le test, un identifiant par ligne (src_uid ou sample_<i>.json)."
)


@app.command()
def train(
    data_dir: Path = typer.Option(DATA_DIR, help="Dossier des sample_*.json."),
    test_ids: Path = typer.Option(SPLIT_PATH, help=TEST_IDS_HELP),
    output: Path = typer.Option(MODEL_PATH, help="Fichier du modèle sauvegardé."),
    n_splits: int = typer.Option(5, help="Nombre de folds pour régler les seuils."),
) -> None:
    """Entraîne le modèle retenu sur tout ce qui n'est pas dans le test, règle les seuils par CV."""
    start = time.perf_counter()
    if not test_ids.exists():
        if test_ids != SPLIT_PATH:
            console.print(f"[red]Fichier introuvable : {test_ids}[/red]")
            raise typer.Exit(1)
        # premier lancement : on tire le test figé (20 %, stratifié) et on l'écrit
        df = frame_from_records(read_records(data_dir))
        split_train_test(df, binarize_tags(df)[0], SPLIT_PATH)
    records = read_records(data_dir, read_ids(test_ids), exclude=True)
    if not records:
        console.print("[red]Aucun problème d'entraînement trouvé.[/red]")
        raise typer.Exit(1)
    train_df = add_code_columns(frame_from_records(records))
    Y_train, tags = binarize_tags(train_df)
    spec = MODELS[FINAL_MODEL]
    # seuils réglés sur les probabilités hors-fold, jamais sur des lignes déjà vues
    P_oof = cross_val_proba(spec, train_df, Y_train, list(cv_folds(Y_train, n_splits)))
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": build_model(spec).fit(train_df, Y_train),
            "thresholds": tune_thresholds(Y_train, P_oof),
            "tags": tags,
            # top-20 figé sur les fréquences du train, pas sur le jeu évalué
            "scopes": make_scopes(Y_train, tags),
            "name": FINAL_MODEL,
            # pour détecter une évaluation sur des problèmes vus à l'entraînement
            "train_uids": set(train_df["src_uid"]),
        },
        output,
        compress=3,
    )
    console.print(
        f"Modèle sauvegardé dans [bold]{output}[/bold] "
        f"({len(train_df)} problèmes, {n_splits} folds, {time.perf_counter() - start:.0f} s)"
    )


@app.command()
def predict(
    file: Path = typer.Argument(..., exists=True, help="Fichier JSON d'un problème."),
    model_path: Path = typer.Option(MODEL_PATH, "--model"),
    top: int = typer.Option(5, help="Nombre de tags les plus probables à afficher."),
) -> None:
    """Affiche les tags prédits et les probabilités d'un problème."""
    bundle = _load_bundle(model_path)
    _, P, pred = _predict(bundle, [json.loads(file.read_text())])
    tags = bundle["tags"]
    order = np.argsort(-P[0])
    predicted = [tags[k] for k in order if pred[0, k]]
    console.print(
        "Tags prédits :", ", ".join(predicted) if predicted else "[dim]aucun[/dim]"
    )

    table = Table(title=f"Top {top} des probabilités")
    for col in ("tag", "probabilité", "seuil", "prédit"):
        table.add_column(col)
    for k in order[:top]:
        table.add_row(
            tags[k],
            f"{P[0, k]:.2f}",
            f"{bundle['thresholds'][k]:.2f}",
            "oui" if pred[0, k] else "non",
        )
    console.print(table)


def _print_metrics(metrics: pd.DataFrame, title: str) -> None:
    table = Table(title=title)
    table.add_column("périmètre")
    for name in metrics.columns:
        table.add_column(name, justify="right")
    for scope, row in metrics.iterrows():
        table.add_row(scope, *(f"{v:.3f}" for v in row))
    console.print(table)


def _print_report(report: pd.DataFrame) -> None:
    table = Table(title="Rapport par tag")
    for col in report.columns:
        table.add_column(col, justify="left" if col == "tag" else "right")
    for _, row in report.iterrows():
        table.add_row(
            row["tag"],
            *(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row.iloc[1:]),
        )
    console.print(table)


def _predictions_frame(
    df: pd.DataFrame, P: np.ndarray, pred: np.ndarray, tags: list[str]
) -> pd.DataFrame:
    """Une ligne par problème : vrais tags, tags prédits, puis une probabilité par tag."""
    out = pd.DataFrame({
        "src_uid": df["src_uid"],
        "true_tags": ["|".join(sorted(t)) for t in df["tags"]],
        "predicted_tags": ["|".join(tags[k] for k in np.flatnonzero(row)) for row in pred],
    })  # fmt: skip
    return pd.concat([out, pd.DataFrame(P.round(4), columns=tags)], axis=1)


@app.command()
def evaluate(
    folder: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Dossier de sample_*.json."
    ),
    test_ids: Path = typer.Argument(SPLIT_PATH, exists=True, help=TEST_IDS_HELP),
    model_path: Path = typer.Option(MODEL_PATH, "--model"),
    all_files: bool = typer.Option(
        False, "--all", help="Ignorer la liste et évaluer tout le dossier."
    ),
    predictions: Path | None = typer.Option(
        None, help="CSV où écrire les prédictions de chaque problème."
    ),
    per_tag: bool = typer.Option(True, help="Afficher le rapport par tag."),
) -> None:
    """Prédit les problèmes du test puis affiche PR-AUC, MF1, mF1, acc, P, R et le rapport par tag."""
    start = time.perf_counter()
    bundle = _load_bundle(model_path)
    records = read_records(folder, None if all_files else read_ids(test_ids))
    if not records:
        console.print(f"[red]Aucun problème de {test_ids} trouvé dans {folder}.[/red]")
        raise typer.Exit(1)
    seen = sum(r.get("src_uid") in bundle["train_uids"] for r in records)
    if seen:
        console.print(
            f"[yellow]Attention : {seen} problèmes évalués ont servi à l'entraînement.[/yellow]"
        )

    df, P, pred = _predict(bundle, records)
    tags = bundle["tags"]
    if predictions is not None:
        predictions.parent.mkdir(parents=True, exist_ok=True)
        _predictions_frame(df, P, pred, tags).to_csv(predictions, index=False)
        console.print(f"Prédictions écrites dans [bold]{predictions}[/bold]")

    Y, _ = binarize_tags(df, tags)
    metrics = compute_metrics(Y, P, bundle["thresholds"], bundle["scopes"])
    _print_metrics(
        metrics_table(metrics), f"Métriques sur {len(df)} problèmes ({bundle['name']})"
    )
    if per_tag:
        _print_report(per_tag_report(Y, P, bundle["thresholds"], tags))
    console.print(f"Durée : {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    app()
