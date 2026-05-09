"""
KD-Tree — Binary space partitioning for exact k-NN search.
O(log N) average case, degrades to O(N) in high dimensions.
"""

import numpy as np
import heapq
from typing import List, Tuple, Callable


class KDNode:
    """A single node in the KD-Tree."""
    __slots__ = ["item", "left", "right"]

    def __init__(self, item: dict):
        self.item = item
        self.left = None
        self.right = None


class KDTree:
    """
    K-Dimensional Tree for spatial partitioning.
    Each node splits space along one dimension (cycling through all dimensions).
    Search prunes entire subtrees when the closest possible point in that
    subtree can't beat the current best — the 'ball within hyperslab' check.
    """

    def __init__(self, dims: int):
        self.dims = dims
        self.root = None

    def _insert(self, node: KDNode, item: dict, depth: int) -> KDNode:
        if node is None:
            return KDNode(item)

        axis = depth % self.dims
        item_emb = item["emb"]
        node_emb = node.item["emb"]

        if item_emb[axis] < node_emb[axis]:
            node.left = self._insert(node.left, item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)

        return node

    def insert(self, item: dict):
        """Insert a vector item into the tree."""
        self.root = self._insert(self.root, item, 0)

    def _knn(self, node: KDNode, query: np.ndarray, k: int, depth: int,
             dist_fn: Callable, heap: list):
        """
        Recursive k-NN search with pruning.
        Uses a max-heap (negated distances) to maintain top-k candidates.
        """
        if node is None:
            return

        node_emb = np.array(node.item["emb"], dtype=np.float32)
        d = dist_fn(query, node_emb)

        # Max-heap: push negative distance so largest (worst) is on top
        if len(heap) < k:
            heapq.heappush(heap, (-d, node.item["id"]))
        elif d < -heap[0][0]:
            heapq.heapreplace(heap, (-d, node.item["id"]))

        axis = depth % self.dims
        diff = query[axis] - node.item["emb"][axis]

        # Visit closer subtree first
        closer = node.left if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        self._knn(closer, query, k, depth + 1, dist_fn, heap)

        # Prune: only visit farther subtree if it could contain closer points
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, query, k, depth + 1, dist_fn, heap)

    def knn(self, query: np.ndarray, k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        """
        Find k nearest neighbors.
        Returns list of (distance, id) sorted by distance ascending.
        """
        heap = []  # max-heap using negated distances
        self._knn(self.root, query, k, 0, dist_fn, heap)

        # Convert from max-heap to sorted list
        results = [(-d, item_id) for d, item_id in heap]
        results.sort(key=lambda x: x[0])
        return results

    def rebuild(self, items: list):
        """Rebuild the tree from a list of items."""
        self.root = None
        for item in items:
            self.insert(item)
