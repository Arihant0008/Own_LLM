"""
rag.py — The Complete RAG Pipeline
====================================

This single file handles the entire Retrieval-Augmented Generation flow:

    Question
      ↓  chunk_text()           — split documents into overlapping windows
      ↓  embed_text()           — convert text to vectors via Ollama
      ↓  VectorStore.search()   — find nearest chunks
      ↓  build_prompt()         — assemble context + question
      ↓  generate()             — call Ollama LLM for the answer
    Answer

Every function returns intermediate results so the Streamlit UI can display
each step of the pipeline — making the system fully explainable.

Architecture:
    This file talks to Ollama (localhost:11434) via plain HTTP requests.
    No LangChain, no LlamaIndex, no abstractions over abstractions.
    One requests.post() call for embeddings, one for generation.

Interview Notes:
    - "Why not use LangChain?" → I wanted to understand every layer of the
      RAG pipeline. LangChain hides the prompt construction, retrieval logic,
      and embedding calls behind abstractions that make debugging harder.
    - "How do you handle hallucination?" → The prompt explicitly instructs
      the model to only use provided context. If the answer isn't in the
      retrieved chunks, the model says so instead of making things up.
    - "What embedding model do you use?" → nomic-embed-text via Ollama.
      It produces 768-dimensional vectors optimized for retrieval tasks.

Dependencies:
    - requests: HTTP calls to Ollama API
    - numpy: vector operations (used by VectorStore internally)
"""

import requests
from typing import List, Optional

from vector_store import VectorStore


# =====================================================================
#  CONFIGURATION
# =====================================================================
# These match the defaults from the original .env file.
# Ollama must be running locally with these models pulled.

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"       # 768-dimensional embeddings
GEN_MODEL = "llama3.2"                 # Chat/generation model


# =====================================================================
#  OLLAMA API — Thin Wrappers
# =====================================================================

def check_ollama() -> bool:
    """
    Check if Ollama server is running and reachable.

    Returns:
        True if Ollama responds to /api/tags, False otherwise.

    Interview Note:
        We check /api/tags instead of just pinging the port because
        it confirms the Ollama API is actually serving, not just that
        something is listening on 11434.
    """
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False
    except Exception:
        return False


def get_available_models() -> list:
    """
    Fetch the list of models currently available in Ollama.

    Returns:
        List of model name strings, or empty list on failure.
    """
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def embed_text(text: str) -> Optional[list]:
    """
    Generate an embedding vector for the given text using Ollama.

    Args:
        text: The input text to embed.

    Returns:
        A list of floats (the embedding vector), or None on failure.

    Interview Note:
        nomic-embed-text produces 768-dimensional vectors. Each dimension
        captures a different semantic feature of the text. Similar texts
        will have similar vectors (low cosine distance).

    API Call:
        POST /api/embeddings
        {"model": "nomic-embed-text", "prompt": "your text here"}
        → {"embedding": [0.123, -0.456, ...]}
    """
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("embedding") or data.get("embeddings", [None])[0]
    except Exception as e:
        return None


def generate(prompt: str) -> Optional[str]:
    """
    Generate a text response from the LLM using Ollama.

    Args:
        prompt: The full prompt including context and question.

    Returns:
        The generated text response, or None on failure.

    Interview Note:
        stream=False means we wait for the complete response.
        In production you'd stream token-by-token for better UX,
        but for an interview demo, waiting is simpler and more reliable.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": GEN_MODEL,
                "prompt": prompt,
                "stream": False,
            },
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        return None


# =====================================================================
#  TEXT CHUNKING
# =====================================================================

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 30) -> List[str]:
    """
    Split text into overlapping chunks by word count.

    This is the same chunking logic from the original engine_process.py,
    preserved exactly because it works well for educational demos.

    Args:
        text:       The full document text
        chunk_size: Maximum words per chunk (default 250)
        overlap:    Words shared between consecutive chunks (default 30)

    Returns:
        List of chunk strings

    Example:
        Text with 500 words, chunk_size=250, overlap=30:
        → Chunk 1: words[0:250]      (250 words)
        → Chunk 2: words[220:470]    (250 words, shares 30 with chunk 1)
        → Chunk 3: words[440:500]    (60 words, final chunk)

    Interview Note:
        Overlap ensures that sentences split across chunk boundaries
        aren't lost. If a key sentence spans words 245-255, both chunk 1
        and chunk 2 will contain it. This improves retrieval recall at
        the cost of slightly more storage and embedding computation.

        The step size = chunk_size - overlap = 250 - 30 = 220 words.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = chunk_size - overlap
    i = 0
    while i < len(words):
        end = min(i + chunk_size, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
        i += step
    return chunks


# =====================================================================
#  PROMPT CONSTRUCTION
# =====================================================================

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context provided below.

If the answer is not contained in the context, respond exactly with:
"I could not find sufficient information in the retrieved documents."

Do not make up information. Do not use knowledge outside the provided context.

Context:
{context}

Question: {question}

Answer:"""


def build_prompt(question: str, chunks: List[dict]) -> str:
    """
    Construct the RAG prompt from retrieved chunks and the question.

    Interview Note:
        The prompt explicitly constrains the model to use only the
        provided context. This is the primary defense against hallucination
        in RAG systems. The "respond exactly with" instruction gives the
        model a safe fallback when context is insufficient.
    """
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"--- Chunk {i + 1} (distance: {chunk['distance']}) ---\n"
            f"{chunk['chunk_text']}"
        )
    context = "\n\n".join(context_parts)
    return PROMPT_TEMPLATE.format(context=context, question=question)


# =====================================================================
#  DOCUMENT INGESTION
# =====================================================================

def ingest_document(
    title: str,
    text: str,
    vector_store: VectorStore,
    chunk_size: int = 250,
    overlap: int = 30,
) -> dict:
    """
    Full document ingestion pipeline: chunk → embed → index.

    Args:
        title:        Document title
        text:         Full document text
        vector_store: The VectorStore to insert into
        chunk_size:   Words per chunk
        overlap:      Overlap words between chunks

    Returns:
        {
            "title": str,
            "chunks_created": int,
            "chunk_texts": [str, ...],
            "embedding_dim": int,
            "doc_ids": [int, ...],
            "errors": [str, ...]    # any chunks that failed to embed
        }

    Interview Note:
        Each chunk is embedded independently. This means a 1000-word
        document with chunk_size=250 produces ~4 chunks, each requiring
        a separate Ollama API call. Batch embedding would be faster but
        Ollama's /api/embeddings endpoint processes one text at a time.
    """
    # Step 1: Chunk the text
    chunks = chunk_text(text, chunk_size, overlap)

    result = {
        "title": title,
        "chunks_created": 0,
        "chunk_texts": chunks,
        "embedding_dim": 0,
        "doc_ids": [],
        "errors": [],
    }

    if not chunks:
        result["errors"].append("No text to chunk.")
        return result

    # Step 2 + 3: Embed each chunk and insert into vector store
    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk)
        if embedding is None:
            result["errors"].append(f"Failed to embed chunk {i + 1}")
            continue

        doc_id = vector_store.insert_document(title, chunk, embedding)
        result["doc_ids"].append(doc_id)
        result["chunks_created"] += 1
        result["embedding_dim"] = len(embedding)

    return result


# =====================================================================
#  RAG QUERY — The Main Pipeline
# =====================================================================

def query(
    question: str,
    vector_store: VectorStore,
    k: int = 3,
    algorithm: str = "hnsw",
    metric: str = "cosine",
) -> dict:
    """
    Execute the full RAG pipeline and return all intermediate results.

    This is the core function that the Streamlit UI calls. It returns
    every intermediate result so the UI can display the complete pipeline:

        Step A: Question (input)
        Step B: Embedding (dimension, preview, model used)
        Step C: Retrieved chunks (text, distance, rank)
        Step D: Prompt sent to LLM (full text)
        Step E: Final answer (LLM response)

    Returns:
        {
            "question":         str,
            "embedding_dim":    int,
            "embedding_preview": list[float],   # first 8 values
            "embed_model":      str,
            "retrieved_chunks": list[dict],
            "search_latency_us": int,
            "algorithm":        str,
            "metric":           str,
            "k":                int,
            "prompt":           str,
            "answer":           str,
            "gen_model":        str,
            "error":            str or None,
        }

    Interview Note:
        Returning all intermediate results is intentional. In an interview,
        you can show exactly what the system does at each step instead of
        just showing "question in, answer out". This transparency is what
        separates an educational project from a black-box wrapper.
    """
    result = {
        "question": question,
        "embedding_dim": 0,
        "embedding_preview": [],
        "embed_model": EMBED_MODEL,
        "retrieved_chunks": [],
        "search_latency_us": 0,
        "algorithm": algorithm,
        "metric": metric,
        "k": k,
        "prompt": "",
        "answer": "",
        "gen_model": GEN_MODEL,
        "error": None,
    }

    # ── Step B: Embed the question ──────────────────────────────
    query_embedding = embed_text(question)
    if query_embedding is None:
        result["error"] = "Failed to generate embedding. Is Ollama running?"
        return result

    result["embedding_dim"] = len(query_embedding)
    result["embedding_preview"] = [round(v, 4) for v in query_embedding[:8]]

    # ── Step C: Retrieve nearest chunks ─────────────────────────
    chunks, latency = vector_store.search(
        query_embedding, k=k, algorithm=algorithm, metric=metric
    )
    result["retrieved_chunks"] = chunks
    result["search_latency_us"] = latency

    if not chunks:
        result["answer"] = (
            "I could not find sufficient information in the retrieved documents."
        )
        return result

    # ── Step D: Build the prompt ────────────────────────────────
    prompt = build_prompt(question, chunks)
    result["prompt"] = prompt

    # ── Step E: Generate the answer ─────────────────────────────
    answer = generate(prompt)
    if answer is None:
        result["error"] = "Failed to generate response. Is Ollama running?"
        result["answer"] = ""
    else:
        result["answer"] = answer

    return result
