"""
VectorDB Python Engine — Child Process IPC (stdin/stdout JSON)

No Flask, no extra port. Node.js spawns this process and communicates
via newline-delimited JSON messages over stdin/stdout.

Protocol:
  Node.js sends:  {"action": "search", "params": {...}}\n
  Python replies:  {"ok": true, "data": {...}}\n
"""

import sys
import json
import time
import numpy as np

from hnsw import HNSW
from kdtree import KDTree
from bruteforce import BruteForce
from distances import get_dist_fn, cosine


# =====================================================================
#  VECTOR DATABASE — Demo 16D index
# =====================================================================

DIMS = 16


class VectorDB:
    """Unified interface over all 3 search algorithms (16D demo vectors)."""

    def __init__(self, dims):
        self.dims = dims
        self.store = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(M=16, ef_construction=200)
        self.next_id = 1

    def insert(self, metadata, category, emb, dist_fn):
        item = {"id": self.next_id, "metadata": metadata, "category": category, "emb": emb}
        self.next_id += 1
        self.store[item["id"]] = item
        self.bf.insert(item)
        self.kdt.insert(item)
        self.hnsw.insert(item, dist_fn)
        return item["id"]

    def remove(self, item_id):
        if item_id not in self.store:
            return False
        del self.store[item_id]
        self.bf.remove(item_id)
        self.hnsw.remove(item_id)
        self.kdt.rebuild(list(self.store.values()))
        return True

    def search(self, query, k, metric, algo):
        q = np.array(query, dtype=np.float32)
        dist_fn = get_dist_fn(metric)
        t0 = time.perf_counter()

        if algo == "bruteforce":
            raw = self.bf.knn(q, k, dist_fn)
        elif algo == "kdtree":
            raw = self.kdt.knn(q, k, dist_fn)
        else:
            raw = self.hnsw.knn(q, k, 50, dist_fn)

        elapsed_us = int((time.perf_counter() - t0) * 1_000_000)

        hits = []
        for dist, item_id in raw:
            if item_id in self.store:
                item = self.store[item_id]
                hits.append({
                    "id": item["id"],
                    "metadata": item["metadata"],
                    "category": item["category"],
                    "distance": round(dist, 6),
                    "embedding": item["emb"]
                })

        return {"results": hits, "latencyUs": elapsed_us, "algo": algo, "metric": metric}

    def benchmark(self, query, k, metric):
        q = np.array(query, dtype=np.float32)
        dist_fn = get_dist_fn(metric)

        def time_it(fn):
            t = time.perf_counter()
            fn()
            return int((time.perf_counter() - t) * 1_000_000)

        return {
            "bruteforceUs": time_it(lambda: self.bf.knn(q, k, dist_fn)),
            "kdtreeUs": time_it(lambda: self.kdt.knn(q, k, dist_fn)),
            "hnswUs": time_it(lambda: self.hnsw.knn(q, k, 50, dist_fn)),
            "itemCount": len(self.store)
        }

    def all_items(self):
        return [{
            "id": item["id"],
            "metadata": item["metadata"],
            "category": item["category"],
            "embedding": item["emb"]
        } for item in self.store.values()]

    def hnsw_info(self):
        return self.hnsw.get_info()

    def size(self):
        return len(self.store)


# =====================================================================
#  DOCUMENT DATABASE — HNSW over real Ollama embeddings (768D)
# =====================================================================

class DocumentDB:
    def __init__(self):
        self.store = {}
        self.hnsw = HNSW(M=16, ef_construction=200)
        self.bf = BruteForce()
        self.next_id = 1
        self.dims = 0

    def insert(self, title, text, emb):
        if self.dims == 0:
            self.dims = len(emb)
        item_id = self.next_id
        self.next_id += 1
        self.store[item_id] = {"id": item_id, "title": title, "text": text, "emb": emb}
        vi = {"id": item_id, "metadata": title, "category": "doc", "emb": emb}
        self.hnsw.insert(vi, cosine)
        self.bf.insert(vi)
        return item_id

    def search(self, query, k, max_dist=0.7):
        if not self.store:
            return []
        q = np.array(query, dtype=np.float32)
        raw = self.bf.knn(q, k, cosine) if len(self.store) < 10 else self.hnsw.knn(q, k, 50, cosine)
        results = []
        for d, item_id in raw:
            if item_id in self.store and d <= max_dist:
                doc = self.store[item_id]
                results.append({"id": doc["id"], "title": doc["title"], "text": doc["text"], "distance": round(d, 4)})
        return results

    def remove(self, item_id):
        if item_id not in self.store:
            return False
        del self.store[item_id]
        self.hnsw.remove(item_id)
        self.bf.remove(item_id)
        return True

    def all_docs(self):
        result = []
        for d in self.store.values():
            preview = d["text"][:120] + ("…" if len(d["text"]) > 120 else "")
            result.append({"id": d["id"], "title": d["title"], "preview": preview, "words": len(d["text"].split())})
        return result

    def size(self):
        return len(self.store)

    def get_dims(self):
        return self.dims


# =====================================================================
#  TEXT CHUNKER
# =====================================================================

def chunk_text(text, chunk_words=250, overlap_words=30):
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]
    chunks, step, i = [], chunk_words - overlap_words, 0
    while i < len(words):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
        i += step
    return chunks


# =====================================================================
#  DEMO DATA
# =====================================================================

DEMO_DATA = [
    ("Linked List: nodes connected by pointers", "cs",
     [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
    ("Binary Search Tree: O(log n) search and insert", "cs",
     [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
    ("Dynamic Programming: memoization overlapping subproblems", "cs",
     [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
    ("Graph BFS and DFS: breadth and depth first traversal", "cs",
     [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
    ("Hash Table: O(1) lookup with collision chaining", "cs",
     [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
    ("Calculus: derivatives integrals and limits", "math",
     [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
    ("Linear Algebra: matrices eigenvalues eigenvectors", "math",
     [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
    ("Probability: distributions random variables Bayes theorem", "math",
     [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
    ("Number Theory: primes modular arithmetic RSA cryptography", "math",
     [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
    ("Combinatorics: permutations combinations generating functions", "math",
     [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
    ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
     [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
    ("Sushi: vinegared rice raw fish and nori rolls", "food",
     [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
    ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
     [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
    ("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
     [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
    ("Croissant: laminated pastry with buttery flaky layers", "food",
     [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
    ("Basketball: fast-paced shooting dribbling slam dunks", "sports",
     [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
    ("Football: tackles touchdowns field goals and strategy", "sports",
     [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
    ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
     [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
    ("Chess: openings endgames tactics strategic board game", "sports",
     [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
    ("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
     [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]),
]


# =====================================================================
#  REQUEST HANDLER
# =====================================================================

db = VectorDB(DIMS)
doc_db = DocumentDB()

# Load demo data
dfn = get_dist_fn("cosine")
for meta, cat, emb in DEMO_DATA:
    db.insert(meta, cat, emb, dfn)


def handle(msg):
    """Handle a single JSON-RPC request from Node.js."""
    action = msg.get("action", "")
    p = msg.get("params", {})

    try:
        if action == "search":
            return db.search(p["v"], p.get("k", 5), p.get("metric", "cosine"), p.get("algo", "hnsw"))

        elif action == "insert":
            item_id = db.insert(p["metadata"], p["category"], p["embedding"], get_dist_fn("cosine"))
            return {"id": item_id}

        elif action == "delete":
            return {"ok": db.remove(p["id"])}

        elif action == "items":
            return db.all_items()

        elif action == "benchmark":
            return db.benchmark(p["v"], p.get("k", 5), p.get("metric", "cosine"))

        elif action == "hnsw_info":
            return db.hnsw_info()

        elif action == "stats":
            return {"count": db.size(), "dims": DIMS,
                    "algorithms": ["bruteforce", "kdtree", "hnsw"],
                    "metrics": ["euclidean", "cosine", "manhattan"]}

        elif action == "chunk":
            return {"chunks": chunk_text(p.get("text", ""), 250, 30)}

        elif action == "doc_insert_batch":
            ids = []
            for chunk in p.get("chunks", []):
                ids.append(doc_db.insert(chunk["title"], chunk["text"], chunk["embedding"]))
            return {"ids": ids, "chunks": len(ids), "dims": doc_db.get_dims()}

        elif action == "doc_search":
            return {"contexts": doc_db.search(p["embedding"], p.get("k", 3))}

        elif action == "doc_delete":
            return {"ok": doc_db.remove(p["id"])}

        elif action == "doc_list":
            return doc_db.all_docs()

        elif action == "doc_status":
            return {"docCount": doc_db.size(), "docDims": doc_db.get_dims()}

        elif action == "health":
            return {"status": "ok", "demoVectors": db.size(), "documents": doc_db.size()}

        else:
            return {"error": f"unknown action: {action}"}

    except Exception as e:
        return {"error": str(e)}


# =====================================================================
#  MAIN LOOP — Read JSON from stdin, write JSON to stdout
# =====================================================================

if __name__ == "__main__":
    # Signal to Node.js that we're ready
    sys.stdout.write(json.dumps({"ready": True, "demoVectors": db.size()}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            result = handle(msg)
            sys.stdout.write(json.dumps(result) + "\n")
            sys.stdout.flush()
        except json.JSONDecodeError:
            sys.stdout.write(json.dumps({"error": "invalid JSON"}) + "\n")
            sys.stdout.flush()
