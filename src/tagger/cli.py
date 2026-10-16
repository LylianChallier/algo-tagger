"""CLI : tagger train | predict | evaluate."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from tagger.data import (
    DATA_DIR,
    SPLIT_PATH,
    binarize_tags,
    cv_folds,
    frame_from_records,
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


@app.command()
def train(
    data_dir: Path = typer.Option(DATA_DIR, help="Dossier des sample_*.json."),
    output: Path = typer.Option(MODEL_PATH, help="Fichier du modèle sauvegardé."),
    n_splits: int = typer.Option(5, help="Nombre de folds pour régler les seuils."),
) -> None:
    """Entraîne le modèle retenu sur les 80 % hors test, règle les seuils par CV, sauvegarde."""
    start = time.perf_counter()
    df = add_code_columns(frame_from_records(read_records(data_dir)))
    Y, tags = binarize_tags(df)
    train_idx, _ = split_train_test(df, Y)
    train_df, Y_train = df.iloc[train_idx].reset_index(drop=True), Y[train_idx]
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
        },
        output,
        compress=3,
    )
    console.print(
        f"Modèle sauvegardé dans [bold]{output}[/bold] "
        f"({len(train_df)} problèmes, {time.perf_counter() - start:.0f} s)"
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


@app.command()
def evaluate(
    folder: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Dossier de sample_*.json."
    ),
    model_path: Path = typer.Option(MODEL_PATH, "--model"),
    only_test: bool = typer.Option(
        True,
        help="Ne garder que les problèmes du test figé s'il y en a dans le dossier.",
    ),
    per_tag: bool = typer.Option(True, help="Afficher le rapport par tag."),
) -> None:
    """PR-AUC, MF1, mF1, accuracy, précision et rappel (37 tags et top-20), puis rapport par tag."""
    start = time.perf_counter()
    bundle = _load_bundle(model_path)
    records = read_records(folder)
    if only_test and SPLIT_PATH.exists():
        test_uids = set(SPLIT_PATH.read_text().split())
        held_out = [r for r in records if r.get("src_uid") in test_uids]
        if held_out:
            records = held_out
        else:
            console.print(
                "[yellow]Aucun problème du test figé dans ce dossier : tout est évalué.[/yellow]"
            )
    if not records:
        console.print("[red]Aucun fichier sample_*.json trouvé.[/red]")
        raise typer.Exit(1)

    df, P, _ = _predict(bundle, records)
    tags = bundle["tags"]
    Y, _ = binarize_tags(df, tags)
    metrics = metrics_table(
        compute_metrics(Y, P, bundle["thresholds"], bundle["scopes"])
    )

    table = Table(title=f"Métriques sur {len(df)} problèmes ({bundle['name']})")
    table.add_column("périmètre")
    for name in metrics.columns:
        table.add_column(name, justify="right")
    for scope, row in metrics.iterrows():
        table.add_row(scope, *(f"{v:.3f}" for v in row))
    console.print(table)

    if per_tag:
        report = per_tag_report(Y, P, bundle["thresholds"], tags)
        detail = Table(title="Rapport par tag")
        for col in report.columns:
            detail.add_column(col, justify="left" if col == "tag" else "right")
        for _, row in report.iterrows():
            detail.add_row(
                row["tag"],
                *(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row.iloc[1:]),
            )
        console.print(detail)
    console.print(f"Durée : {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    app()
