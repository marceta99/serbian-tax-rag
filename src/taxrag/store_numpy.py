"""Vector search in memory: compare the question's vector with every chunk's and keep the closest.

Comparing with all of them is fine for a few thousand chunks; M5 moves this into Postgres.
"""

import numpy as np


def search(vectors: np.ndarray, query: np.ndarray, k: int) -> list[tuple[int, float]]:
    """(row, cosine) of the k rows closest to `query`, best first.

    All vectors have length 1, so the dot product is the cosine: 1 = same meaning, 0 = unrelated.
    """
    scores = vectors @ query
    best = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in best]
