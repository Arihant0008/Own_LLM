# RAG + Vector Search Engine

This project is a Python and Streamlit demo of a Retrieval-Augmented Generation workflow with three vector search backends:

- HNSW
- KD-Tree
- Brute Force

It is designed to make the full pipeline visible and easy to explain: document ingestion, chunking, embedding, vector search, prompt assembly, and LLM answer generation through Ollama.

## Overview

The app lets you paste text or upload a `.txt` file, embeds the content with a local Ollama model, stores the vectors in three different indexes, and then compares retrieval quality and latency across them.

The codebase stays intentionally small and explicit so it is easy to understand without relying on higher-level frameworks.

## Project Structure

```
.
├── app.py
├── rag.py
├── vector_store.py
├── algorithms/
│   ├── __init__.py
│   ├── bruteforce.py
│   ├── distances.py
│   ├── hnsw.py
│   └── kdtree.py
├── requirements.txt
└── README.md
```

### Main Files

- [app.py](app.py): Streamlit user interface and interactive tabs.
- [rag.py](rag.py): Chunking, retrieval, prompt construction, and Ollama requests.
- [vector_store.py](vector_store.py): Keeps the search backends aligned on the same data.
- [algorithms/](algorithms): Search and distance implementations.

## Features

- Document ingestion from pasted text or `.txt` upload.
- Chunking with overlap for retrieval-friendly context windows.
- Embedding generation through local Ollama models.
- Three search backends for comparison.
- Distance metrics including cosine, Euclidean, and Manhattan.
- RAG chat with step-by-step visibility into the pipeline.
- Benchmark-style comparison of latency and retrieval accuracy.

## How It Works

1. The user provides a document.
2. The document is split into overlapping chunks.
3. Each chunk is embedded with `nomic-embed-text`.
4. The vectors are inserted into HNSW, KD-Tree, and brute-force indexes.
5. A query is embedded and searched against the selected index.
6. Retrieved chunks are assembled into a prompt.
7. Ollama generates the final response.

## Requirements

- Python 3.9 or newer
- Ollama installed locally
- The following models pulled locally:
  - `nomic-embed-text`
  - `llama3.2`

## Installation

```bash
pip install -r requirements.txt
```

If you are using a virtual environment, activate it before installing dependencies.

## Ollama Setup

Start Ollama and download the required models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

If you already have Ollama running as a service, you only need to pull the models.

## Running The App

```bash
streamlit run app.py
```

Open the app in your browser at http://localhost:8501.

## UI Tabs

### Document Ingestion

Paste content or upload a text file, then inspect how the data is chunked and indexed.

### Vector Search

Run a query against a chosen backend and compare the returned chunks and distances.

### RAG Chat

Ask questions and inspect the end-to-end flow, including embeddings, retrieval, and prompt assembly.

### Algorithm Comparison

Compare the three backends side by side to see accuracy and latency differences.

## Notes On The Algorithms

- HNSW is optimized for fast approximate nearest-neighbor search.
- KD-Tree is easy to reason about but loses efficiency in higher dimensions.
- Brute force is the baseline for correctness and comparison.

## Troubleshooting

- If the app cannot reach Ollama, make sure `ollama serve` is running.
- If embeddings fail, confirm that `nomic-embed-text` is installed locally.
- If generation fails, confirm that `llama3.2` is installed locally.
- If Streamlit does not start, verify that the dependencies installed successfully in the active Python environment.

## Why This Repo Exists

The goal of this project is to demonstrate a full RAG workflow in a way that is easy to inspect, explain, and benchmark. It is useful both as a learning project and as an interview-ready technical demo.
