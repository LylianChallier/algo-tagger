"""Features : TF-IDF de l'énoncé, des spécifications, du code et des tokens AST."""

import ast
import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


def _called_name(call: ast.Call) -> str | None:
    """Nom de la fonction appelée : f(x) -> f, heapq.heappush(x) -> heappush."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_recursive(fn: ast.FunctionDef) -> bool:
    """Vrai si la fonction s'appelle elle-même."""
    return any(
        isinstance(n, ast.Call) and _called_name(n) == fn.name for n in ast.walk(fn)
    )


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
        elif isinstance(node, ast.FunctionDef) and _is_recursive(node):
            tokens.append("RECURSIVE_FN")
    return " ".join(tokens)


def add_code_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la colonne `ast` (calculée une fois, le parsing est coûteux)."""
    out = df.copy()
    out["ast"] = out["source_code"].map(ast_tokens)
    return out


# Colonne du DataFrame lue par chaque bloc
BLOCK_COLUMNS = {
    "statement": "statement",
    "input_spec": "input_spec",
    "output_spec": "output_spec",
    "code": "source_code",
    "ast": "ast",
}


def _tfidf(block: str) -> TfidfVectorizer:
    """Vectoriseur adapté à chaque source de texte."""
    if block == "code":
        # identifiants et appels de bibliothèque ; la casse porte du sens (Counter, deque)
        return TfidfVectorizer(
            token_pattern=r"[A-Za-z_]\w*",
            lowercase=False,
            min_df=3,
            max_features=20_000,
            sublinear_tf=True,
        )
    if block == "ast":
        # tokens déjà normalisés (For>For, CALL_heappush) : ni minuscules ni découpage
        return TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, min_df=3, sublinear_tf=True
        )
    # texte en anglais : unigrammes + bigrammes ("shortest path", "modulo 10")
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=50_000 if block == "statement" else 20_000,
        sublinear_tf=True,
        stop_words="english",
    )


def build_features(weights: dict[str, float]) -> ColumnTransformer:
    """Un TF-IDF par bloc, concaténés ; `weights` donne les blocs et leur poids.

    Chaque TF-IDF sort des lignes de norme L2 égale à 1 : le poids w d'un bloc
    fixe donc directement sa norme w dans le vecteur concaténé, c'est-à-dire
    son influence relative face à la pénalité de la LR.
    """
    return ColumnTransformer(
        [(block, _tfidf(block), BLOCK_COLUMNS[block]) for block in weights],
        transformer_weights=dict(weights),
    )
