"""Chargement des JSON et nettoyage des énoncés."""

import ast
import json
import re
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import (
    MultilabelStratifiedKFold,
    MultilabelStratifiedShuffleSplit,
)
from joblib import Parallel, delayed

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "code_classification_dataset"
SPLIT_PATH = ROOT / "data" / "splits" / "test_ids.txt"

# Le LaTeX Codeforces est délimité par $$$...$$$
_MATH = re.compile(r"\$\$\$(.*?)\$\$\$", re.DOTALL)
_TEX_SYMBOLS = {
    r"\leq": "<=", r"\le": "<=", r"\geq": ">=", r"\ge": ">=", r"\neq": "!=", r"\ne": "!=",
    r"\cdot": "*", r"\times": "*", r"\ldots": "...", r"\dots": "...",
}  # fmt: skip


def clean_latex(text: str | None) -> str:
    """Retire les $$$ et transforme les symboles LaTeX courants en ASCII."""
    if not isinstance(text, str):  # None ou NaN
        return ""

    def convert(match: re.Match) -> str:
        expr = match.group(1)
        # les commandes les plus longues d'abord : \leq avant \le
        for tex, ascii_ in sorted(_TEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
            expr = expr.replace(tex, f" {ascii_} ")
        return " " + re.sub(r"[\\{}]", " ", expr) + " "

    return _MATH.sub(convert, text)


def python2_to_3(code: str) -> str:
    """Convertit du Python 2 en Python 3 (print x, xrange, raw_input...) avec 2to3.

    Renvoie le code d'origine si la conversion échoue. lib2to3 disparaît en
    Python 3.13 : le projet vise 3.12.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from lib2to3.refactor import RefactoringTool, get_fixers_from_package

        tool = RefactoringTool(get_fixers_from_package("lib2to3.fixes"))
        try:
            return str(tool.refactor_string(code.rstrip() + "\n", "<code>"))
        except Exception:  # noqa: BLE001 - 2to3 lève des erreurs de types variés
            return code


def _parses(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return True


RAW_COLUMNS = [
    "src_uid", "prob_desc_description", "prob_desc_input_spec", "prob_desc_output_spec",
    "prob_desc_notes", "prob_desc_time_limit", "prob_desc_memory_limit",
    "source_code", "difficulty", "tags",
]  # fmt: skip
# en dessous, lancer des processus coûte plus cher que la conversion elle-même
_PARALLEL_MIN = 16


def normalize_codes(codes: list[str | None]) -> list[str]:
    """Normalise une liste de codes ; les conversions 2to3, lentes, sont parallélisées."""
    codes = [c or "" for c in codes]
    broken = [i for i, c in enumerate(codes) if not _parses(c)]
    if len(broken) >= _PARALLEL_MIN:
        converted = Parallel(n_jobs=-1)(delayed(python2_to_3)(codes[i]) for i in broken)
    else:
        converted = [python2_to_3(codes[i]) for i in broken]
    out = list(codes)
    for i, new_code in zip(broken, converted):
        if _parses(new_code):
            out[i] = new_code
    return out


def frame_from_records(rows: list[dict]) -> pd.DataFrame:
    """Construit le DataFrame de features à partir de dictionnaires au format du jeu de données.

    Les champs absents (tags, difficulté...) sont tolérés : utile pour prédire
    sur un problème nouveau.
    """
    df = pd.DataFrame(rows).reindex(columns=[*RAW_COLUMNS, "lang"])
    df["source_code_raw"] = df["source_code"]
    df["source_code"] = normalize_codes(df["source_code_raw"].tolist())
    for col, raw in {
        "input_spec": "prob_desc_input_spec",
        "output_spec": "prob_desc_output_spec",
    }.items():
        df[col] = df[raw].map(clean_latex)
    df["statement"] = df["prob_desc_description"].map(clean_latex)
    df["tags"] = df["tags"].map(lambda t: t if isinstance(t, list) else [])
    df["difficulty"] = pd.to_numeric(df["difficulty"], errors="coerce")
    df.loc[df["difficulty"] < 0, "difficulty"] = np.nan  # -1 = inconnue
    return df


def read_ids(path: str | Path) -> set[str]:
    """Identifiants listés dans un fichier, un par ligne : src_uid ou nom de fichier.

    `sample_12.json` et `sample_12` désignent le même problème.
    """
    lines = Path(path).read_text().splitlines()
    return {Path(line.strip()).stem for line in lines if line.strip()}


def read_records(
    data_dir: str | Path, ids: set[str] | None = None, exclude: bool = False
) -> list[dict]:
    """Lit les sample_*.json d'un dossier.

    Avec `ids`, ne garde que les problèmes dont le src_uid ou le nom de fichier
    est listé (ou, si `exclude`, ceux qui ne le sont pas : c'est le train).
    """
    records = []
    for path in sorted(Path(data_dir).glob("sample_*.json")):
        record = json.loads(path.read_text())
        if ids is not None:
            listed = path.stem in ids or record.get("src_uid") in ids
            if listed == exclude:
                continue
        records.append(record)
    return records


def load_dataset(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """Charge tous les sample_*.json dans un DataFrame prêt pour les features."""
    return frame_from_records(read_records(data_dir))


def binarize_tags(
    df: pd.DataFrame, tags: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Matrice binaire (n, K) des tags et liste ordonnée des noms.

    `tags` impose le vocabulaire (celui du modèle) ; les tags inconnus sont ignorés.
    """
    tags = tags or sorted({t for ts in df["tags"] for t in ts})
    index = {t: i for i, t in enumerate(tags)}
    Y = np.zeros((len(df), len(tags)), dtype=int)
    for row, ts in enumerate(df["tags"]):
        for t in ts:
            if t in index:
                Y[row, index[t]] = 1
    return Y, tags


def split_train_test(
    df: pd.DataFrame, Y: np.ndarray, path: Path = SPLIT_PATH, test_size: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Indices (train, test). Le test est tiré une seule fois puis relu depuis `path`.

    Stratification multi-label : chaque tag garde à peu près la même
    proportion dans le test, y compris les tags rares.
    """
    if not path.exists():
        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=SEED
        )
        _, test_idx = next(splitter.split(np.zeros(len(df)), Y))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(df["src_uid"].iloc[sorted(test_idx)]))
    test_uids = set(path.read_text().split())
    is_test = df["src_uid"].isin(test_uids).to_numpy()
    return np.where(~is_test)[0], np.where(is_test)[0]


def cv_folds(
    Y: np.ndarray, n_splits: int = 5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Folds stratifiés multi-label : 5 -> 5 x 20 %, 10 -> 10 x 10 %."""
    kfold = MultilabelStratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=SEED
    )
    yield from kfold.split(np.zeros(len(Y)), Y)
