"""
algorithms — Custom vector search implementations.

This package contains hand-written implementations of three nearest-neighbor
search algorithms and three distance metrics. These are the core technical
value of the project — no external vector DB libraries are used.

Interview Note:
    "I implemented HNSW, KD-Tree, and Brute Force from scratch to understand
     how production vector databases like Pinecone and Weaviate work internally."
"""

from .hnsw import HNSW
from .kdtree import KDTree
from .bruteforce import BruteForce
from .distances import get_dist_fn, cosine, euclidean, manhattan
