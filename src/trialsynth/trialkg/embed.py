"""Query-text embeddings.

The model must be the one trialsynth embedded the release with.
"""

from functools import lru_cache

from trialsynth.trialkg.db import config


@lru_cache(maxsize=1)
def model():
    """Return the sentence-transformers model, loading it on first use."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


def embed(text: str) -> list[float]:
    """Embed a text.

    Parameters
    ----------
    text :
        The text to embed.

    Returns
    -------
    :
        The normalized embedding.
    """
    return model().encode(text, normalize_embeddings=True).tolist()
