"""Features : TF-IDF de l'énoncé, TF-IDF du code, tokens AST, difficulté."""

import ast
import math
import re
import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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


_MATH = re.compile(r"\$\$\$(.*?)\$\$\$", re.DOTALL)
_SUBSCRIPT = re.compile(r"_\{[^}]*\}|_\w")
_SCI = re.compile(r"(\d+)?\*?10\^(\d+)")


def _last_name(expr: str) -> str | None:
    """Dernier identifiant d'une expression, indices retirés : 'x, a_i' -> 'a'."""
    names = re.findall(r"[A-Za-z]+", _SUBSCRIPT.sub("", expr))
    return names[-1] if names else None


def _bound_label(bound: str) -> str | None:
    """Ordre de grandeur d'une borne : '2 \\cdot 10^5' -> '1e5', 'n' -> 'n'."""
    bound = re.sub(r"\\cdot|\\times", "*", bound)
    bound = re.sub(r"[\s{}~()]", "", bound)
    if m := _SCI.search(bound):
        value = int(m.group(1) or 1) * 10 ** int(m.group(2))
    elif bound.isdigit():
        value = int(bound)
    else:
        return _last_name(bound)
    return f"1e{math.floor(math.log10(value))}" if value > 0 else None


def constraint_tokens(
    input_spec: str | None,
    time_limit: str | None = None,
    memory_limit: str | None = None,
) -> str:
    """Tokens des contraintes : '1 \\le n \\le 2 \\cdot 10^5' -> 'BOUND_n_1e5'.

    L'ordre de grandeur de n trahit la complexité attendue (n = 2e5 exclut
    O(n^2)), donc la famille d'algorithmes. On ajoute le plus grand ordre de
    grandeur et les limites de temps / mémoire.
    """
    tokens: list[str] = []
    exponents: list[int] = []
    for expr in _MATH.findall(input_spec if isinstance(input_spec, str) else ""):
        expr = re.sub(r"\\leq?|<=|&lt;=?|<", r"\\le", expr)
        parts = expr.split("\\le")
        if len(parts) < 2:
            continue
        var, label = _last_name(parts[-2]), _bound_label(parts[-1])
        if var and label:
            tokens.append(f"BOUND_{var}_{label}")
            if label.startswith("1e"):
                exponents.append(int(label[2:]))
    if exponents:
        tokens.append(f"MAXBOUND_1e{max(exponents)}")
    for prefix, raw in (("TIME", time_limit), ("MEM", memory_limit)):
        if isinstance(raw, str) and (m := re.match(r"\s*(\d+(?:\.\d+)?)", raw)):
            tokens.append(f"{prefix}_{m.group(1)}")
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
    spec_tfidf = {
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_features": 20_000,
        "sublinear_tf": True,
        "stop_words": "english",
    }
    blocks = {
        "input_spec": TfidfVectorizer(**spec_tfidf),
        "output_spec": TfidfVectorizer(**spec_tfidf),
        "notes": TfidfVectorizer(**spec_tfidf),
        # tokens déjà normalisés : pas de lowercase ni de découpage
        "constraints": TfidfVectorizer(
            token_pattern=r"\S+", lowercase=False, min_df=3, sublinear_tf=True
        ),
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
