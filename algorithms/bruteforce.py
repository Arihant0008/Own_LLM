"""
Brute Force k-NN search — O(N·d) baseline.
"""

import numpy as np
from typing import List, Tuple, Callable, Optional


class BruteForce:
    """Exact nearest neighbor search by exhaustive distance computation."""

    def __init__(self):
        self.items = {}  # id -> { id, metadata, category, emb }

    def insert(self, item: dict):
        """Insert a vector item."""
        self.items[item["id"]] = item

    def knn(self, query: np.ndarray, k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        """
        Find k nearest neighbors by brute force.
        Returns list of (distance, id) sorted by distance.
        """
        if not self.items:
            return []

        results = []
        for item in self.items.values():
            d = dist_fn(query, np.array(item["emb"], dtype=np.float32))
            results.append((d, item["id"]))

        results.sort(key=lambda x: x[0])
        return results[:k]

    def remove(self, item_id: int) -> bool:
        """Remove an item by ID."""
        if item_id in self.items:
            del self.items[item_id]
            return True
        return False

    def size(self) -> int:
        return len(self.items)
