
from typing import Sequence

import numpy as np


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384


class EmbeddingService:
    """
    Generate normalized semantic embeddings using Sentence Transformers.

    The model is loaded lazily, so importing this module does not
    trigger a model download or consume model memory.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        device: str | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if (
            not isinstance(expected_dimension, int)
            or isinstance(expected_dimension, bool)
            or expected_dimension <= 0
        ):
            raise ValueError("Expected dimension must be a positive integer.")

        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.device = device
        self._model = None

    def _load_model(self):
        """Load the embedding model only when first needed."""

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {}

            if self.device is not None:
                kwargs["device"] = self.device

            self._model = SentenceTransformer(
                self.model_name,
                **kwargs,
            )

        return self._model

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Convert a batch of text strings into normalized embeddings.

        Returns one 384-dimensional vector per input string.
        """

        if isinstance(texts, (str, bytes)):
            raise TypeError("Texts must be a sequence of strings, not a string.")

        if not isinstance(texts, Sequence):
            raise TypeError("Texts must be a sequence of strings.")

        if not texts:
            return []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(
                    f"Text at index {index} must be a string."
                )

            if not text.strip():
                raise ValueError(
                    f"Text at index {index} cannot be empty."
                )

        model = self._load_model()

        embeddings = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        expected_shape = (
            len(texts),
            self.expected_dimension,
        )

        if embeddings.shape != expected_shape:
            raise ValueError(
                f"Unexpected embedding shape: {embeddings.shape}. "
                f"Expected: {expected_shape}."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain non-finite values.")

        return embeddings.tolist()

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for one text string."""

        return self.embed_texts([text])[0]
