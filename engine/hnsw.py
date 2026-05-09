"""
HNSW — Hierarchical Navigable Small World Graph

The same algorithm used by Pinecone, Weaviate, Chroma, and Milvus.
Builds a multilayer graph where each layer is progressively sparser.
Searches start at the top layer and zoom in, achieving O(log N)
complexity instead of O(N) for brute force.

Implementation Details:
- M: max neighbors per node per layer (default 16)
- M0: max neighbors at layer 0 (= 2*M = 32)
- ef_construction: beam width during insertion (default 200)
- mL: level multiplier = 1/ln(M)
- Random level assignment follows exponential distribution
"""

import numpy as np
import heapq
import math
import random
from typing import List, Tuple, Callable, Dict, Optional


class HNSWNode:
    """A node in the HNSW graph."""
    __slots__ = ["item", "max_layer", "neighbors"]

    def __init__(self, item: dict, max_layer: int):
        self.item = item
        self.max_layer = max_layer
        # neighbors[layer] = list of neighbor node IDs
        self.neighbors = [[] for _ in range(max_layer + 1)]


class HNSW:
    """
    Hierarchical Navigable Small World graph for approximate k-NN search.

    Why it's fast:
    - Upper layers act like a highway — you quickly get to the right neighborhood
    - Layer 0 has all nodes with dense connections for fine-grained search
    - Higher layers have exponentially fewer nodes with longer-range connections
    """

    def __init__(self, M: int = 16, ef_construction: int = 200):
        self.M = M                    # max neighbors per layer
        self.M0 = 2 * M              # max neighbors at layer 0
        self.ef_construction = ef_construction
        self.mL = 1.0 / math.log(M)  # level multiplier
        self.graph: Dict[int, HNSWNode] = {}
        self.top_layer = -1
        self.entry_point = -1
        self.rng = random.Random(42)

    def _random_level(self) -> int:
        """
        Assign a random level using exponential distribution.
        Most nodes get level 0, fewer get level 1, even fewer get level 2, etc.
        """
        return int(math.floor(-math.log(self.rng.random()) * self.mL))

    def _search_layer(self, query: np.ndarray, entry_id: int, ef: int,
                      layer: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        """
        Beam search within a single layer of the graph.

        Uses two priority queues:
        - candidates (min-heap): nodes to explore next
        - found (max-heap): best results so far

        The search expands candidates greedily, stopping when the closest
        unexplored candidate is farther than the worst result in 'found'.
        """
        visited = set()
        entry_emb = np.array(self.graph[entry_id].item["emb"], dtype=np.float32)
        d0 = dist_fn(query, entry_emb)

        visited.add(entry_id)
        # candidates: min-heap (closest first)
        candidates = [(d0, entry_id)]
        # found: max-heap (negated, so worst result on top)
        found = [(-d0, entry_id)]

        while candidates:
            cd, cid = heapq.heappop(candidates)

            # If closest candidate is farther than worst found, stop
            if len(found) >= ef and cd > -found[0][0]:
                break

            node = self.graph.get(cid)
            if node is None or layer >= len(node.neighbors):
                continue

            for nid in node.neighbors[layer]:
                if nid in visited or nid not in self.graph:
                    continue
                visited.add(nid)

                n_emb = np.array(self.graph[nid].item["emb"], dtype=np.float32)
                nd = dist_fn(query, n_emb)

                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        # Convert max-heap to sorted results
        results = [(-d, nid) for d, nid in found]
        results.sort(key=lambda x: x[0])
        return results

    def _select_neighbors(self, candidates: List[Tuple[float, int]], max_m: int) -> List[int]:
        """Select the closest max_m neighbors from candidates."""
        return [nid for _, nid in candidates[:max_m]]

    def insert(self, item: dict, dist_fn: Callable):
        """
        Insert a new item into the HNSW graph.

        Process:
        1. Assign a random level to the new node
        2. Starting from the entry point at the top layer, greedily descend
           to the node's assigned level
        3. At each layer from the assigned level down to 0:
           - Run beam search to find ef_construction nearest neighbors
           - Connect to the M closest neighbors bidirectionally
           - Prune over-connected neighbors if needed
        """
        item_id = item["id"]
        level = self._random_level()
        node = HNSWNode(item, level)
        self.graph[item_id] = node

        # First node — just set as entry point
        if self.entry_point == -1:
            self.entry_point = item_id
            self.top_layer = level
            return

        query = np.array(item["emb"], dtype=np.float32)
        ep = self.entry_point

        # Phase 1: Greedy descent from top layer down to node's level
        for lc in range(self.top_layer, level, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(query, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        # Phase 2: Insert at each layer from min(topLayer, level) down to 0
        for lc in range(min(self.top_layer, level), -1, -1):
            W = self._search_layer(query, ep, self.ef_construction, lc, dist_fn)
            max_m = self.M0 if lc == 0 else self.M
            selected = self._select_neighbors(W, max_m)
            node.neighbors[lc] = selected

            # Add bidirectional connections
            for nid in selected:
                if nid not in self.graph:
                    continue
                neighbor = self.graph[nid]
                if len(neighbor.neighbors) <= lc:
                    neighbor.neighbors.extend(
                        [] for _ in range(lc + 1 - len(neighbor.neighbors))
                    )

                neighbor.neighbors[lc].append(item_id)

                # Prune if over-connected
                if len(neighbor.neighbors[lc]) > max_m:
                    n_emb = np.array(neighbor.item["emb"], dtype=np.float32)
                    distances = []
                    for c in neighbor.neighbors[lc]:
                        if c in self.graph:
                            c_emb = np.array(self.graph[c].item["emb"], dtype=np.float32)
                            distances.append((dist_fn(n_emb, c_emb), c))
                    distances.sort(key=lambda x: x[0])
                    neighbor.neighbors[lc] = [c for _, c in distances[:max_m]]

            if W:
                ep = W[0][1]

        # Update entry point if new node is at a higher layer
        if level > self.top_layer:
            self.top_layer = level
            self.entry_point = item_id

    def knn(self, query: np.ndarray, k: int, ef: int,
            dist_fn: Callable) -> List[Tuple[float, int]]:
        """
        Search for k nearest neighbors.

        Process:
        1. Start at the entry point (top layer)
        2. Greedily descend through upper layers (ef=1)
        3. At layer 0, do a full beam search with ef candidates
        4. Return top-k results
        """
        if self.entry_point == -1:
            return []

        ep = self.entry_point

        # Greedy descent through upper layers
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(query, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        # Full beam search at layer 0
        W = self._search_layer(query, ep, max(ef, k), 0, dist_fn)
        return W[:k]

    def remove(self, item_id: int):
        """Remove a node and clean up all references to it."""
        if item_id not in self.graph:
            return

        # Remove from all neighbor lists
        for nid, node in self.graph.items():
            for layer_nbrs in node.neighbors:
                if item_id in layer_nbrs:
                    layer_nbrs.remove(item_id)

        # Update entry point if needed
        if self.entry_point == item_id:
            self.entry_point = -1
            for nid in self.graph:
                if nid != item_id:
                    self.entry_point = nid
                    break

        del self.graph[item_id]

    def get_info(self) -> dict:
        """
        Return graph structure info for visualization.
        Includes layer stats, node/edge counts per layer, and full graph topology.
        """
        if not self.graph:
            return {
                "topLayer": -1, "nodeCount": 0,
                "nodesPerLayer": [], "edgesPerLayer": [],
                "nodes": [], "edges": []
            }

        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes_list = []
        edges_list = []

        for nid, node in self.graph.items():
            nodes_list.append({
                "id": nid,
                "metadata": node.item.get("metadata", ""),
                "category": node.item.get("category", ""),
                "maxLyr": node.max_layer
            })

            for lc in range(min(node.max_layer + 1, max_l)):
                nodes_per_layer[lc] += 1
                if lc < len(node.neighbors):
                    for nbr_id in node.neighbors[lc]:
                        if nid < nbr_id:  # avoid double counting
                            edges_per_layer[lc] += 1
                            edges_list.append({"src": nid, "dst": nbr_id, "lyr": lc})

        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.graph),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes_list,
            "edges": edges_list
        }

    def size(self) -> int:
        return len(self.graph)
