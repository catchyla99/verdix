import os
import numpy as np
from fastembed import TextEmbedding
import config

_model: TextEmbedding = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=config.EMBEDDING_MODEL)
    return _model


def embed_query(text: str) -> list[float]:
    model = get_model()
    result = list(model.embed([text]))
    return result[0].tolist()


def embed_batch(texts: list[str], batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
    model = get_model()
    embeddings = list(model.embed(texts, batch_size=batch_size))
    return np.array(embeddings)
