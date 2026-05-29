"""
vector_store.py — Unified In-Memory Vector Store
=================================================

Wraps all three custom search algorithms (HNSW, KD-Tree, Brute Force)
behind a single interface. Every document chunk lives in all three indices
simultaneously so we can compare search behavior and latency.

Architecture:
    ┌─────────────────────────────────────────┐
    │             VectorStore                 │
    │                                         │
    │  documents{}  ──►  HNSW (approximate)   │
    │                ──►  KDTree (exact*)      │
    │                ──►  BruteForce (exact)   │
    └─────────────────────────────────────────┘

    * KDTree is exact in low dims, degrades in high dims (768D).

Interview Notes:
    - "Why maintain three indices?" → To compare approximate vs exact search,
      demonstrate speed/accuracy tradeoffs, and show why HNSW dominates.
    - "Why is KDTree slow here?" → The curse of dimensionality. KDTree prunes
      branches using single-axis distance, which becomes useless in 768D.
    - "How does HNSW achieve O(log N)?" → Multilayer skip-list structure.
      Upper layers have fewer nodes with long-range connections (highway),
      lower layers have all nodes with short-range connections (local roads).

Data Flow:
    insert_document(title, text, embedding)
        → creates item dict
        → inserts into HNSW (with cosine distance for graph construction)
        → inserts into BruteForce
        → rebuilds KDTree from scratch

    search(query_embedding, k, algorithm, metric)
        → routes to the selected algorithm's knn() method
        → enriches raw (distance, id) results with document text
        → returns results + latency in microseconds
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Optional

from algorithms import HNSW, KDTree, BruteForce, get_dist_fn, cosine


class VectorStore:
    """
    Unified in-memory vector store that maintains HNSW, KDTree, and
    BruteForce indices simultaneously for search and benchmarking.

    No persistence — this is an interview demo, not a production database.
    Data lives in memory for the duration of the Streamlit session.
    """

    def __init__(self):
        # ── Document storage ────────────────────────────────────
        # Master store: doc_id → {id, title, chunk_text, embedding}
        self.documents: Dict[int, dict] = {}
        self.next_id: int = 1
        self.dims: int = 0  # Set on first insert (adapts to embedding model)

        # ── Search indices ──────────────────────────────────────
        # All three are maintained in parallel for comparison
        self.hnsw = HNSW(M=16, ef_construction=200)
        self.kdtree: Optional[KDTree] = None
        self.bruteforce = BruteForce()

    # ================================================================
    #  INSERT
    # ================================================================

    def insert_document(self, title: str, chunk_text: str, embedding: list) -> int:
        """
        Insert a single document chunk into all three indices.

        Args:
            title:      Document title (used as metadata label)
            chunk_text: The actual text content of this chunk
            embedding:  Vector representation from the embedding model

        Returns:
            The assigned document ID (auto-incrementing integer)

        Interview Note:
            Each chunk gets its own ID and is treated as a separate vector.
            The title groups chunks that came from the same source document.
        """
        doc_id = self.next_id
        self.next_id += 1

        # Detect embedding dimension on first insert
        if self.dims == 0:
            self.dims = len(embedding)

        # Store the full document record
        self.documents[doc_id] = {
            "id": doc_id,
            "title": title,
            "chunk_text": chunk_text,
            "embedding": embedding,
        }

        # The algorithm files expect items in this format:
        #   { id: int, metadata: str, category: str, emb: list }
        # This is the interface contract from the original engine_process.py
        algo_item = {
            "id": doc_id,
            "metadata": title,
            "category": "doc",
            "emb": embedding,
        }

        # Insert into all three indices
        self.hnsw.insert(algo_item, cosine)
        self.bruteforce.insert(algo_item)
        self._rebuild_kdtree()

        return doc_id

    # ================================================================
    #  DELETE
    # ================================================================

    def delete_document(self, doc_id: int) -> bool:
        """
        Remove a document chunk from all indices.

        Interview Note:
            KDTree has no remove() method — we rebuild the entire tree.
            This is O(N) but acceptable for an educational demo.
            HNSW remove() is also O(N) because it scans all neighbor lists.
            In production, you'd use tombstone markers + periodic compaction.
        """
        if doc_id not in self.documents:
            return False

        del self.documents[doc_id]
        self.hnsw.remove(doc_id)
        self.bruteforce.remove(doc_id)
        self._rebuild_kdtree()
        return True

    # ================================================================
    #  SEARCH
    # ================================================================

    def search(
        self,
        query_embedding: list,
        k: int = 3,
        algorithm: str = "hnsw",
        metric: str = "cosine",
    ) -> Tuple[List[dict], int]:
        """
        Search for the k nearest chunks to the query vector.

        Args:
            query_embedding: The query vector (same dimension as stored vectors)
            k:               Number of results to return
            algorithm:       "hnsw", "kdtree", or "bruteforce"
            metric:          "cosine", "euclidean", or "manhattan"

        Returns:
            Tuple of (results_list, latency_microseconds)
            Each result: {id, title, chunk_text, distance}

        Interview Note:
            The distance metric used for SEARCH is independent of the metric
            used during HNSW graph construction (which always uses cosine).
            This means HNSW results with non-cosine metrics may be suboptimal
            because the graph structure was optimized for cosine neighborhoods.
        """
        if not self.documents:
            return [], 0

        q = np.array(query_embedding, dtype=np.float32)
        dist_fn = get_dist_fn(metric)

        # ── Timed search ────────────────────────────────────────
        t0 = time.perf_counter()

        if algorithm == "bruteforce":
            raw = self.bruteforce.knn(q, k, dist_fn)
        elif algorithm == "kdtree":
            if self.kdtree is None:
                return [], 0
            raw = self.kdtree.knn(q, k, dist_fn)
        else:  # Default: hnsw
            raw = self.hnsw.knn(q, k, 50, dist_fn)  # ef=50 for search

        latency_us = int((time.perf_counter() - t0) * 1_000_000)

        # ── Enrich results with document text ───────────────────
        results = []
        for dist, item_id in raw:
            if item_id in self.documents:
                doc = self.documents[item_id]
                results.append({
                    "id": doc["id"],
                    "title": doc["title"],
                    "chunk_text": doc["chunk_text"],
                    "distance": round(dist, 6),
                })

        return results, latency_us

    # ================================================================
    #  BENCHMARK
    # ================================================================

    def benchmark(
        self,
        query_embedding: list,
        k: int = 3,
        metric: str = "cosine",
    ) -> dict:
        """
        Run the same query on all three algorithms and compare.

        Returns:
            {
                "hnsw":       {"latency_us": int, "results": [...], "result_ids": [...]},
                "kdtree":     {"latency_us": int, "results": [...], "result_ids": [...]},
                "bruteforce": {"latency_us": int, "results": [...], "result_ids": [...]},
                "overlap":    {"hnsw_vs_bf": float, "kdt_vs_bf": float},
                "doc_count":  int,
            }

        Interview Note:
            BruteForce is the ground truth (exact search). We compare HNSW
            and KDTree results against it to measure recall:
                recall = |approximate ∩ exact| / |exact|
        """
        if not self.documents:
            return {
                "hnsw": {"latency_us": 0, "results": [], "result_ids": []},
                "kdtree": {"latency_us": 0, "results": [], "result_ids": []},
                "bruteforce": {"latency_us": 0, "results": [], "result_ids": []},
                "overlap": {"hnsw_vs_bf": 0.0, "kdt_vs_bf": 0.0},
                "doc_count": 0,
            }

        algos = ["hnsw", "kdtree", "bruteforce"]
        bench = {}

        for algo in algos:
            results, latency = self.search(query_embedding, k, algo, metric)
            bench[algo] = {
                "latency_us": latency,
                "results": results,
                "result_ids": [r["id"] for r in results],
            }

        # ── Overlap analysis (recall vs brute force ground truth) ──
        bf_ids = set(bench["bruteforce"]["result_ids"])
        hnsw_ids = set(bench["hnsw"]["result_ids"])
        kdt_ids = set(bench["kdtree"]["result_ids"])

        bench["overlap"] = {
            "hnsw_vs_bf": len(hnsw_ids & bf_ids) / max(len(bf_ids), 1),
            "kdt_vs_bf": len(kdt_ids & bf_ids) / max(len(bf_ids), 1),
        }
        bench["doc_count"] = len(self.documents)

        return bench

    # ================================================================
    #  STATISTICS
    # ================================================================

    def stats(self) -> dict:
        """
        Return index statistics for the dashboard.

        Interview Note:
            HNSW layer distribution shows the exponential decay —
            most nodes are at layer 0, very few at higher layers.
            This is the key insight: upper layers act as "express lanes".
        """
        hnsw_info = self.hnsw.get_info()

        return {
            "document_count": len(self.documents),
            "embedding_dims": self.dims,
            "hnsw_top_layer": hnsw_info.get("topLayer", -1),
            "hnsw_node_count": hnsw_info.get("nodeCount", 0),
            "hnsw_nodes_per_layer": hnsw_info.get("nodesPerLayer", []),
            "hnsw_edges_per_layer": hnsw_info.get("edgesPerLayer", []),
            "bruteforce_count": self.bruteforce.size(),
        }

    # ================================================================
    #  INTERNAL HELPERS
    # ================================================================

    def _rebuild_kdtree(self):
        """
        Rebuild KDTree from all current documents.

        Interview Note:
            KDTree doesn't support single-node deletion, so we rebuild
            the entire tree after any insert or delete. This is O(N·d)
            where N is document count and d is dimensionality.
            In practice, this is fast enough for < 10K documents.
        """
        if self.dims == 0:
            return
        self.kdtree = KDTree(self.dims)
        for doc in self.documents.values():
            item = {
                "id": doc["id"],
                "metadata": doc["title"],
                "category": "doc",
                "emb": doc["embedding"],
            }
            self.kdtree.insert(item)

    def get_all_documents(self) -> list:
        """Return all documents for the UI document list."""
        result = []
        for doc in self.documents.values():
            text = doc["chunk_text"]
            preview = text[:150] + ("…" if len(text) > 150 else "")
            result.append({
                "id": doc["id"],
                "title": doc["title"],
                "preview": preview,
                "words": len(text.split()),
            })
        return result

    def get_unique_titles(self) -> list:
        """Return unique document titles (for grouping chunks)."""
        return list(set(doc["title"] for doc in self.documents.values()))

    def get_chunks_by_title(self, title: str) -> list:
        """Return all chunk IDs belonging to a document title."""
        return [
            doc["id"]
            for doc in self.documents.values()
            if doc["title"] == title
        ]
