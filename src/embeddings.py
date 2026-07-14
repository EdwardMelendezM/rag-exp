"""Embedder: wrapper sobre sentence-transformers.

Carga el modelo de forma lazy (solo cuando se necesita encode) para que los
tests no necesiten descargar pesos de HuggingFace. Para tests hay un
FakeEmbedder que devuelve vectores deterministas basados en hash del texto.

Uso:
    emb = Embedder()                       # usa el modelo de config
    vectors = emb.encode(["text1", "text2"])  # np.ndarray (n, dim)
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Protocol

import numpy as np

from src.utils.config import load_config

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbedderLike(Protocol):
    """Protocol que cumplen tanto Embedder real como FakeEmbedder."""

    def encode(self, texts: list[str]) -> np.ndarray: ...
    @property
    def dim(self) -> int: ...


class Embedder:
    """Wrapper real sobre sentence-transformers."""

    def __init__(self, model_name: str | None = None, dim: int | None = None) -> None:
        cfg = load_config()
        self.model_name = model_name or cfg["embeddings"]["model"]
        self._dim = dim
        self._model: SentenceTransformer | None = None  # lazy

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return self._dim
        # Codifica un texto trivial para descubrir la dimensión sin descargar
        # nada si el modelo ya está en cache.
        return int(self.encode(["dim_probe"]).shape[1])

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415

            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
        return self._model


class FakeEmbedder:
    """Embedder determinista para tests. No descarga modelos.

    Genera vectores de dimensión fija donde cada componente depende del
    hash del texto. Vectores del mismo texto son idénticos; textos
    distintos producen vectores con baja similitud coseno.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            vectors[i] = rng.standard_normal(self._dim).astype(np.float32)
        # Normalizar para que dot(a, b) == coseno.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        result: np.ndarray = vectors / norms
        return result

    @property
    def dim(self) -> int:
        return self._dim
