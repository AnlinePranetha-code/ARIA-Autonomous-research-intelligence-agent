
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding model loaded successfully!")

    return model


def generate_embeddings(texts):
    """
    Generate dense vector embeddings for multiple text passages.

    Args:
        texts: List of text strings.

    Returns:
        NumPy array containing embeddings.
    """

    if not texts:
        raise ValueError("Text list cannot be empty.")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("All inputs must be non-empty strings.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=len(texts) > 32,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype(np.float32)


def generate_query_embedding(query):
    """
    Generate an embedding for a user's research question.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        query.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.astype(np.float32)


def get_embedding_dimension():
    """
    Return the dimensionality of the embedding model.
    """

    model = get_embedding_model()

    return model.get_embedding_dimension()
