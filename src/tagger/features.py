"""Features : TF-IDF de l'énoncé, TF-IDF du code, tokens AST, difficulté."""

import ast
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _called_name(call: ast.Call) -> str | None:
    """Nom de la fonction appelée : f(x) -> f, heapq.heappush(x) -> heappush."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def ast_tokens(code: str | None) -> str:
    """Résume le code en tokens structurels séparés par des espaces.

    Chaîne vide si le code ne parse pas (Python 2 pour l'essentiel) : on
    préfère ne rien dire plutôt que d'inventer une structure.
    """
    if not code:
        return ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # séquences d'échappement douteuses
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ""

    tokens: list[str] = []
    for node in ast.walk(tree):
        name = type(node).__name__
        tokens.append(name)
        # paires parent>enfant : "For>For" = boucles imbriquées
        tokens.extend(f"{name}>{type(c).__name__}" for c in ast.iter_child_nodes(node))

        if isinstance(node, ast.Call) and (fn := _called_name(node)):
            tokens.append(f"CALL_{fn}")
        elif isinstance(node, ast.Import):
            tokens.extend(f"IMP_{a.name.split('.')[0]}" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            tokens.append(f"IMP_{node.module.split('.')[0]}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            tokens.append("MOD_OP")
        elif isinstance(node, ast.FunctionDef):
            # récursive si elle s'appelle elle-même
            if any(
                isinstance(n, ast.Call) and _called_name(n) == node.name
                for n in ast.walk(node)
            ):
                tokens.append("RECURSIVE_FN")
    return " ".join(tokens)


def add_code_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne `ast` (calculée une fois, le parsing est coûteux)."""
    out = df.copy()
    out["ast"] = out["source_code"].map(ast_tokens)
    return out


def build_features(
    weights: dict[str, float] | None = None,
    use_difficulty: bool = False,
) -> ColumnTransformer:
    """Assemble les blocs de features ; `weights` pondère chaque bloc.

    Blocs : statement, code, ast (+ difficulty). Retirer une clé de `weights`
    désactive le bloc, ce qui sert aux ablations.
    """
    weights = weights or {"statement": 1.0, "code": 1.0, "ast": 1.0}
    blocks = {
        "statement": TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=50_000,
            sublinear_tf=True,
            stop_words="english",
        ),
        # identifiants et appels de bibliothèque ; la casse porte du sens (Counter, deque)
        "code": TfidfVectorizer(
            token_pattern=r"[A-Za-z_]\w*",
            lowercase=False,
            min_df=3,
            max_features=20_000,
            sublinear_tf=True,
        ),
        "ast": TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, min_df=3, sublinear_tf=True
        ),
    }
    transformers = [
        (name, blocks[name], "source_code" if name == "code" else name)
        for name in weights
    ]
    transformer_weights = dict(weights)

    if use_difficulty:
        # imputation par la médiane + indicateur de valeur manquante, puis standardisation
        transformers.append((
            "difficulty",
            make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
            ),
            ["difficulty"],
        ))  # fmt: skip
        transformer_weights["difficulty"] = 0.3
    return ColumnTransformer(transformers, transformer_weights=transformer_weights)
