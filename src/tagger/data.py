"""Chargement des JSON et nettoyage des énoncés."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Le LaTeX Codeforces est délimité par $$$...$$$
_MATH = re.compile(r"\$\$\$(.*?)\$\$\$", re.DOTALL)
_TEX_SYMBOLS = {
    r"\leq": "<=", r"\le": "<=", r"\geq": ">=", r"\ge": ">=", r"\neq": "!=", r"\ne": "!=",
    r"\cdot": "*", r"\times": "*", r"\ldots": "...", r"\dots": "...",
}  # fmt: skip


def clean_latex(text: str | None) -> str:
    """Retire les $$$ et transforme les symboles LaTeX courants en ASCII."""
    if not text:
        return ""

    def convert(match: re.Match) -> str:
        expr = match.group(1)
        # les commandes les plus longues d'abord : \leq avant \le
        for tex, ascii_ in sorted(_TEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
            expr = expr.replace(tex, f" {ascii_} ")
        return " " + re.sub(r"[\\{}]", " ", expr) + " "

    return _MATH.sub(convert, text)


def load_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Charge tous les sample_*.json dans un DataFrame prêt pour les features."""
    rows = [
        json.loads(p.read_text()) for p in sorted(Path(data_dir).glob("sample_*.json"))
    ]
    df = pd.DataFrame(rows)
    df["statement"] = df["prob_desc_description"].map(clean_latex)
    df["tags"] = df["tags"].map(lambda t: t if isinstance(t, list) else [])
    df["difficulty"] = pd.to_numeric(df["difficulty"], errors="coerce")
    df.loc[df["difficulty"] < 0, "difficulty"] = np.nan  # -1 = inconnue
    return df
