"""
Distance metrics for vector similarity search.
All functions operate on NumPy arrays for performance.
"""

import numpy as np


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean (L2) distance between two vectors."""
    return float(np.sqrt(np.sum((a - b) ** 2)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance (1 - cosine_similarity) between two vectors."""
    na = np.dot(a, a)
    nb = np.dot(b, b)
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(1.0 - np.dot(a, b) / (np.sqrt(na) * np.sqrt(nb)))


def manhattan(a: np.ndarray, b: np.ndarray) -> float:
    """Manhattan (L1) distance between two vectors."""
    return float(np.sum(np.abs(a - b)))


def get_dist_fn(name: str):
    """Return the distance function for the given metric name."""
    if name == "cosine":
        return cosine
    elif name == "manhattan":
        return manhattan
    return euclidean
