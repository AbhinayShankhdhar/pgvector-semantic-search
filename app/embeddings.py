"""Text -> 384-dimension unit vectors with Sentence Transformers.

Vectors are L2-normalized, so cosine distance in pgvector (<=>) ranks them
exactly like cosine similarity.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim), rows L2-normalized."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, expected_dim: int | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        # Newer sentence-transformers renamed the method; prefer the new name.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self.dim = int(get_dim())
        if expected_dim and self.dim != expected_dim:
            raise ValueError(
                f"{model_name} produces {self.dim}-d vectors but EMBEDDING_DIM={expected_dim}. "
                "Change EMBEDDING_DIM and recreate the table."
            )
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return normalize(vecs)


def document_text(title: str, content: str) -> str:
    """What gets embedded for a document: title + body."""
    return f"{title.strip()}. {content.strip()}"
