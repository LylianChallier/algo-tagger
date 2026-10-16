"""Embeddings figés d'un encodeur BERT, mis en cache sur disque."""

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "embeddings"
BERT_MODEL = "bert-base-uncased"
# BERT est limité à 512 positions ; au-delà l'énoncé est tronqué (rare, cf. notebook 02)
MAX_LENGTH = 512


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(
    texts: list[str], model_name: str = BERT_MODEL, batch_size: int = 16
) -> np.ndarray:
    """Encode des textes en vecteurs (n, d) : moyenne des états cachés de la dernière couche.

    Les poids restent figés : on n'entraîne que la tête logistique au-dessus.
    Sur un BERT brut, sentence-transformers ajoute lui-même un mean pooling.
    """
    # import tardif : torch met plusieurs secondes à se charger et la CLI n'en a pas besoin
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=_device())
    model.max_seq_length = MAX_LENGTH
    return model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
    )


def cached_encode(
    texts: list[str], model_name: str = BERT_MODEL, cache_dir: Path = CACHE_DIR
) -> np.ndarray:
    """Comme `encode`, mais relit le résultat depuis le disque s'il existe déjà.

    La clé du cache dépend du modèle et du contenu exact des textes : changer le
    nettoyage du LaTeX invalide donc le cache, sans risque de relire des
    embeddings périmés.
    """
    digest = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
    path = cache_dir / f"{model_name.replace('/', '__')}_{digest}.npy"
    if path.exists():
        return np.load(path)
    X = encode(texts, model_name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X
