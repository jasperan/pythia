"""Lay out everything Pythia remembers on a plane, with related items close together."""

from __future__ import annotations

import numpy as np

_LINK_SIMILARITY = 0.5


def layout(items: list[dict]) -> dict:
    """Project embeddings to 2D and link each item to its closest neighbour.

    ``items`` come from ``OracleCache.memory_vectors``. Coordinates are scaled to 0..1.
    """
    points = [{k: v for k, v in item.items() if k != "embedding"} for item in items]
    if not items:
        return {"points": [], "links": []}

    vectors = np.array([item["embedding"] for item in items], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -1)

    nearest = similarity.argmax(axis=1)
    links = {
        (min(i, int(j)), max(i, int(j)))
        for i, j in enumerate(nearest)
        if similarity[i, j] >= _LINK_SIMILARITY
    }

    for point, (x, y) in zip(points, _project(vectors), strict=True):
        point["x"], point["y"] = round(float(x), 4), round(float(y), 4)
    return {"points": points, "links": sorted(links)}


def _project(vectors: np.ndarray) -> np.ndarray:
    count = len(vectors)
    if count < 4:
        # Too few points for a neighbourhood to mean anything
        flat = np.column_stack([np.arange(count), np.zeros(count)]).astype(np.float32)
    else:
        from sklearn.manifold import TSNE
        from threadpoolctl import threadpool_limits

        perplexity = min(20.0, (count - 1) / 3)
        flat = TSNE(perplexity=perplexity, metric="cosine", init="random", random_state=7)
        # The steps are too small to share between many threads: on a busy machine a thread per core
        # spent 20 s waiting for each other.
        with threadpool_limits(limits=2):
            flat = flat.fit_transform(vectors)
    low, high = flat.min(axis=0), flat.max(axis=0)
    span = np.where(high > low, high - low, 1)
    return np.where(high > low, (flat - low) / span, 0.5)
