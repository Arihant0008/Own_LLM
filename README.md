# 🧠 Own LLM — Build Your Own AI from Scratch

A fully working **Vector Database** built from scratch with a web UI. Implements **HNSW**, **KD-Tree**, and **Brute Force** search algorithms side-by-side, plus a **RAG pipeline** powered by a local LLM via [Ollama](https://ollama.com).

> **Built as an educational project** to show how production vector databases like Pinecone, Weaviate, and Chroma actually work under the hood.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Browser (:8080)                        │
│         PCA Scatter Plot · Search · RAG Chat             │
└─────────────────────┬────────────────────────────────────┘
                      │ REST API
┌─────────────────────▼────────────────────────────────────┐
│              Node.js Express Server                      │
│         REST endpoints · Ollama proxy · Static files     │
│                                                          │
│    ┌──────────────────┐      ┌─────────────────────┐     │
│    │  Python Engine   │      │     Ollama API       │     │
│    │  (child process) │      │   (local AI models)  │     │
│    │                  │      │                      │     │
│    │  • HNSW Graph    │      │  • nomic-embed-text  │     │
│    │  • KD-Tree       │      │  • llama3.2          │     │
│    │  • BruteForce    │      │                      │     │
│    │  • NumPy math    │      │                      │     │
│    └──────────────────┘      └─────────────────────┘     │
└──────────────────────────────────────────────────────────┘
```

**Node.js** is the backend — it serves the frontend, handles all REST endpoints, and talks to Ollama. The **Python engine** runs as a child process (spawned by Node.js) and handles all vector operations via stdin/stdout JSON IPC. **No extra servers, no extra ports** — just `node server.js`.

---

## 🔬 How It Works

```
Your Text
    │
    ▼
Ollama (nomic-embed-text)    ← converts text to a 768-dimensional vector
    │
    ▼
HNSW Index (Python)          ← indexes the vector in a multilayer graph
    │
    ▼
Semantic Search              ← finds nearest neighbors in vector space
    │
    ▼
Ollama (llama3.2)            ← reads retrieved chunks, generates an answer
    │
    ▼
Answer
```

**HNSW** (Hierarchical Navigable Small World) is the same algorithm used by Pinecone, Weaviate, Chroma, and Milvus. It builds a multilayer graph where each layer is progressively sparser — searches start at the top layer and zoom in, achieving **O(log N)** complexity instead of O(N) for brute force.

---

## 📁 Project Structure

```
Own_LLM/
├── server.js                ← Node.js backend (Express, Ollama proxy, spawns Python)
├── package.json             ← Node.js dependencies
├── .env                     ← Environment config (port, Ollama settings)
├── .gitignore
│
├── public/
│   └── index.html           ← Frontend (PCA scatter plot, search UI, RAG chat)
│
└── engine/                  ← Python HNSW engine (pure Python + NumPy)
    ├── engine_process.py    ← IPC handler (stdin/stdout JSON protocol)
    ├── hnsw.py              ← HNSW algorithm implementation
    ├── kdtree.py            ← KD-Tree implementation
    ├── bruteforce.py        ← Brute Force baseline
    ├── distances.py         ← Distance metrics (Cosine, Euclidean, Manhattan)
    └── requirements.txt     ← Python dependencies (just NumPy)
```

---

## 🚀 Quick Start

### Prerequisites

| Tool | Purpose | Install |
|------|---------|---------|
| **Node.js** (v18+) | Backend server | [nodejs.org](https://nodejs.org) |
| **Python** (3.9+) | Vector engine | [python.org](https://python.org) |
| **Ollama** *(optional)* | Local AI models for RAG | [ollama.com](https://ollama.com) |

### Step 1 — Clone & Install

```bash
git clone https://github.com/Arihant0008/Own_LLM.git
cd Own_LLM
```

Install Node.js dependencies:
```bash
npm install
```

Install Python dependencies:
```bash
pip install -r engine/requirements.txt
```

### Step 2 — Configure Environment

Create a `.env` file (or edit the existing one):
```env
PORT=8080
OLLAMA_URL=http://127.0.0.1:11434
EMBED_MODEL=nomic-embed-text
GEN_MODEL=llama3.2
```

### Step 3 — (Optional) Setup Ollama for RAG

```bash
ollama pull nomic-embed-text    # ~274 MB — embedding model
ollama pull llama3.2            # ~2 GB — language model
ollama serve                    # start Ollama server
```

> **Note:** The vector search demo works without Ollama. Ollama is only needed for the Documents tab and Ask AI (RAG) features.

### Step 4 — Run

```bash
node server.js
```

Open **http://localhost:8080** in your browser.

You should see:
```
═══════════════════════════════════════════════════
  🧠 VectorDB — Your Own AI
  http://localhost:8080
  HNSW + KD-Tree + BruteForce (Python engine)
  Ollama: http://127.0.0.1:11434
═══════════════════════════════════════════════════
  ✓ Python engine: 20 demo vectors loaded
  ✓ Ollama: ONLINE (nomic-embed-text + llama3.2)
```

---

## 🎮 Usage Guide

### Tab 1: Search (Demo Vectors)
- Type any concept: `binary tree`, `sushi`, `basketball`, `calculus`
- Choose algorithm: **HNSW**, **KD-Tree**, or **Brute Force**
- Choose distance metric: **Cosine**, **Euclidean**, or **Manhattan**
- Click **⚡ SEARCH** — results appear with distances
- Click **▶ COMPARE ALL ALGOS** to benchmark all 3 algorithms

The scatter plot shows all 20 vectors projected to 2D using PCA. The 4 semantic categories (CS, Math, Food, Sports) form distinct clusters.

### Tab 2: Documents (Real Embeddings)
*Requires Ollama*
- Type a title and paste any text (lecture notes, articles, etc.)
- Click **⚡ EMBED & INSERT**
- Long documents are automatically split into overlapping 250-word chunks
- Each chunk gets a real 768D embedding via `nomic-embed-text`

### Tab 3: Ask AI (RAG Pipeline)
*Requires Ollama*
1. Insert some documents in Tab 2 first
2. Type a question about your documents
3. Click **🤖 ASK AI**

Behind the scenes:
1. Your question → embedded with `nomic-embed-text` (768D vector)
2. HNSW search → finds 3 most semantically similar chunks
3. Retrieved chunks → sent as context to `llama3.2`
4. `llama3.2` → generates an answer based on your documents

---

## 🔧 Algorithm Details

### HNSW (Hierarchical Navigable Small World)
- **Complexity:** O(log N) approximate search
- **Parameters:** M=16 neighbors/layer, ef_construction=200
- **Layer assignment:** Exponential distribution `floor(-log(rand()) / ln(M))`
- **Search:** Greedy descent through upper layers → beam search at layer 0
- Layer 0 has all nodes; higher layers have exponentially fewer nodes
- Same algorithm used in production by Pinecone, Weaviate, Chroma, Milvus

### KD-Tree (K-Dimensional Tree)
- **Complexity:** O(log N) exact search (low dimensions)
- Binary space partitioning, cycling through dimensions
- Prunes subtrees using "ball within hyperslab" distance bounds
- **Weakness:** Degrades at high dimensions (curse of dimensionality)

### Brute Force
- **Complexity:** O(N·d) exact search
- Exhaustive distance computation against every vector
- Used as baseline and fallback for small document sets

---

## 📡 REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/search?v=...&k=5&metric=cosine&algo=hnsw` | Demo vector search |
| `POST` | `/insert` | Insert demo vector |
| `DELETE` | `/delete/:id` | Delete demo vector |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Benchmark all algos |
| `GET` | `/hnsw-info` | HNSW graph structure |
| `GET` | `/stats` | Database statistics |
| `POST` | `/doc/insert` | Insert document (requires Ollama) |
| `GET` | `/doc/list` | List stored documents |
| `DELETE` | `/doc/delete/:id` | Delete document |
| `POST` | `/doc/ask` | RAG pipeline (requires Ollama) |
| `GET` | `/status` | System status |

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | HTML/CSS/JS, Canvas API | UI, PCA scatter plot, chat |
| **Backend** | Node.js, Express | REST API, Ollama proxy |
| **Vector Engine** | Python, NumPy | HNSW, KD-Tree, BruteForce |
| **AI Models** | Ollama (local) | Embeddings + LLM generation |
| **IPC** | stdin/stdout JSON | Node.js ↔ Python communication |

---

## 📜 License

MIT — use this however you want.
