"""
app.py — Streamlit RAG + Vector Search Demo
=============================================

Four-tab interface that makes the entire RAG pipeline visible and explainable.

Tab 1: 📄 Document Ingestion   — Upload, chunk, embed, index
Tab 2: 🔍 Vector Search        — Query with algorithm/metric selection
Tab 3: 💬 RAG Chat             — Full pipeline with step-by-step display
Tab 4: 📊 Algorithm Comparison — Benchmark HNSW vs KDTree vs Brute Force

Architecture:
    app.py  →  rag.py  →  vector_store.py  →  algorithms/
      │                        │
      └── Streamlit UI         └── HNSW / KDTree / BruteForce
                                        │
                                   distances.py

Interview Note:
    "I built a Python-only RAG and vector search demo that lets me compare
     HNSW, KD-Tree, and Brute Force on the same data. The UI shows the full
     pipeline: chunking, embeddings, retrieval, prompt construction, and
     answer generation."
"""

import streamlit as st
import numpy as np
import time

from vector_store import VectorStore
import rag


# =====================================================================
#  PAGE CONFIG & CUSTOM STYLING
# =====================================================================

st.set_page_config(
    page_title="RAG Vector Search Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium dark theme CSS ──────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Global Typography ── */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, .stCode {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Header Gradient ── */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        color: #8b8fa3;
        font-size: 0.95rem;
        font-weight: 400;
        margin-bottom: 1.5rem;
    }

    /* ── Glass Cards ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        transition: border-color 0.3s ease, transform 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(102, 126, 234, 0.25);
        transform: translateY(-1px);
    }

    /* ── Pipeline Steps ── */
    .pipeline-step {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.08) 0%, rgba(118, 75, 162, 0.06) 100%);
        border-left: 3px solid;
        border-radius: 0 12px 12px 0;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .step-a { border-left-color: #667eea; }
    .step-b { border-left-color: #764ba2; }
    .step-c { border-left-color: #f093fb; }
    .step-d { border-left-color: #4facfe; }
    .step-e { border-left-color: #43e97b; }

    .step-label {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.4rem;
        opacity: 0.7;
    }
    .step-title {
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* ── Metric Cards ── */
    .metric-row {
        display: flex;
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        flex: 1;
        background: rgba(102, 126, 234, 0.06);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        background: rgba(102, 126, 234, 0.12);
        border-color: rgba(102, 126, 234, 0.3);
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: 0.6;
        margin-top: 0.2rem;
    }

    /* ── Result Cards ── */
    .result-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.6rem;
        transition: all 0.25s ease;
    }
    .result-card:hover {
        background: rgba(102, 126, 234, 0.05);
        border-color: rgba(102, 126, 234, 0.2);
    }
    .result-rank {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        margin-right: 0.5rem;
    }
    .result-distance {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #4facfe;
        font-weight: 500;
    }
    .result-text {
        font-size: 0.88rem;
        line-height: 1.6;
        color: #c8ccd4;
        margin-top: 0.6rem;
    }
    .result-title {
        font-size: 0.75rem;
        font-weight: 500;
        opacity: 0.5;
        margin-top: 0.4rem;
    }

    /* ── Status Badges ── */
    .status-online {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(67, 233, 123, 0.1);
        color: #43e97b;
        border: 1px solid rgba(67, 233, 123, 0.2);
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-offline {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255, 82, 82, 0.1);
        color: #ff5252;
        border: 1px solid rgba(255, 82, 82, 0.2);
        padding: 0.25rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* ── Benchmark Bars ── */
    .bench-bar-container {
        margin-bottom: 0.9rem;
    }
    .bench-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        font-weight: 500;
        margin-bottom: 0.3rem;
    }
    .bench-bar-bg {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        height: 28px;
        overflow: hidden;
    }
    .bench-bar {
        height: 100%;
        border-radius: 8px;
        display: flex;
        align-items: center;
        padding-left: 0.75rem;
        font-size: 0.72rem;
        font-weight: 600;
        color: white;
        transition: width 0.8s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .bench-bar-hnsw { background: linear-gradient(90deg, #667eea, #764ba2); }
    .bench-bar-kdtree { background: linear-gradient(90deg, #4facfe, #00f2fe); }
    .bench-bar-brute { background: linear-gradient(90deg, #f093fb, #f5576c); }

    /* ── Overlap Badge ── */
    .overlap-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .overlap-full {
        background: rgba(67, 233, 123, 0.12);
        color: #43e97b;
        border: 1px solid rgba(67, 233, 123, 0.25);
    }
    .overlap-partial {
        background: rgba(255, 193, 7, 0.12);
        color: #ffc107;
        border: 1px solid rgba(255, 193, 7, 0.25);
    }
    .overlap-none {
        background: rgba(255, 82, 82, 0.12);
        color: #ff5252;
        border: 1px solid rgba(255, 82, 82, 0.25);
    }

    /* ── Chat Tweaks ── */
    .stChatMessage {
        border-radius: 14px !important;
    }

    /* ── Sidebar polish ── */
    section[data-testid="stSidebar"] {
        background: rgba(14, 17, 23, 0.6);
        backdrop-filter: blur(20px);
    }

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }

    /* ── Hide default header/footer ── */
    #MainMenu { visibility: hidden; }
    header { visibility: hidden; }
    footer { visibility: hidden; }

    /* ── Divider ── */
    .soft-divider {
        border: none;
        border-top: 1px solid rgba(255, 255, 255, 0.06);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
#  SESSION STATE INITIALIZATION
# =====================================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "benchmarks" not in st.session_state:
    st.session_state.benchmarks = []


# =====================================================================
#  SIDEBAR — System Status & Global Stats
# =====================================================================

with st.sidebar:
    st.markdown('<p class="main-header" style="font-size:1.5rem;">🧠 RAG Engine</p>', unsafe_allow_html=True)
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    # Ollama status
    ollama_ok = rag.check_ollama()
    if ollama_ok:
        st.markdown('<span class="status-online">● Ollama Online</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-offline">● Ollama Offline</span>', unsafe_allow_html=True)
        st.caption("Start Ollama: `ollama serve`")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    # Index stats
    stats = st.session_state.vector_store.stats()
    st.markdown(f"""
    <div class="metric-card" style="margin-bottom:0.5rem;">
        <div class="metric-value">{stats['document_count']}</div>
        <div class="metric-label">Chunks Indexed</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1.1rem;">{stats['embedding_dims'] or '—'}</div>
            <div class="metric-label">Dimensions</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1.1rem;">{stats['hnsw_top_layer'] + 1 if stats['hnsw_top_layer'] >= 0 else '—'}</div>
            <div class="metric-label">HNSW Layers</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    st.markdown("**Models**")
    st.caption(f"Embed: `{rag.EMBED_MODEL}`")
    st.caption(f"Generate: `{rag.GEN_MODEL}`")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.caption("Custom HNSW · KD-Tree · Brute Force")
    st.caption("No LangChain · No FAISS · No ChromaDB")


# =====================================================================
#  MAIN CONTENT — Header
# =====================================================================

st.markdown('<p class="main-header">RAG + Vector Search Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Custom HNSW · KD-Tree · Brute Force — every step of the pipeline, visible.</p>', unsafe_allow_html=True)


# =====================================================================
#  TABS
# =====================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📄  Document Ingestion",
    "🔍  Vector Search",
    "💬  RAG Chat",
    "📊  Algorithm Comparison",
])


# =================================================================
#  TAB 1 — Document Ingestion
# =================================================================

with tab1:
    st.markdown("### Ingest Documents")
    st.caption("Upload or paste text → automatic chunking → embedding via Ollama → indexed into all three algorithms.")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    # ── Input Methods ───────────────────────────────────────────
    col_input, col_status = st.columns([2, 1])

    with col_input:
        doc_title = st.text_input(
            "Document Title",
            placeholder="e.g. 'Machine Learning Notes'",
            key="doc_title",
        )

        input_method = st.radio(
            "Input Method",
            ["Paste Text", "Upload File"],
            horizontal=True,
            key="input_method",
        )

        if input_method == "Paste Text":
            doc_text = st.text_area(
                "Paste your document text",
                height=200,
                placeholder="Paste your document content here...",
                key="doc_text",
            )
        else:
            uploaded = st.file_uploader(
                "Upload a .txt file",
                type=["txt"],
                key="doc_upload",
            )
            doc_text = ""
            if uploaded is not None:
                doc_text = uploaded.read().decode("utf-8", errors="replace")
                st.caption(f"📎 Loaded {len(doc_text.split())} words from `{uploaded.name}`")

        # Chunking preview
        if doc_text:
            preview_chunks = rag.chunk_text(doc_text)
            st.caption(f"Preview: **{len(preview_chunks)}** chunks will be created ({len(doc_text.split())} words total)")

    with col_status:
        st.markdown("#### Pipeline Steps")
        st.markdown("""
        <div class="pipeline-step step-a">
            <div class="step-label">Step 1</div>
            <div class="step-title">📝 Text Input</div>
        </div>
        <div class="pipeline-step step-b">
            <div class="step-label">Step 2</div>
            <div class="step-title">✂️ Chunking (250w / 30 overlap)</div>
        </div>
        <div class="pipeline-step step-c">
            <div class="step-label">Step 3</div>
            <div class="step-title">🧮 Embedding (nomic-embed-text)</div>
        </div>
        <div class="pipeline-step step-d">
            <div class="step-label">Step 4</div>
            <div class="step-title">📦 Index (HNSW + KDTree + BF)</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Process Button ──────────────────────────────────────────
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    if st.button("🚀  Process Document", type="primary", use_container_width=True, key="btn_ingest"):
        if not doc_title:
            st.error("Please enter a document title.")
        elif not doc_text or not doc_text.strip():
            st.error("Please provide document text.")
        elif not rag.check_ollama():
            st.error("Ollama is not running. Start it with `ollama serve`.")
        else:
            with st.spinner("Processing document..."):
                progress = st.progress(0, text="Chunking text...")
                result = {"chunks_created": 0, "doc_ids": [], "errors": [], "embedding_dim": 0}

                # Chunk
                chunks = rag.chunk_text(doc_text)
                progress.progress(10, text=f"Created {len(chunks)} chunks. Embedding...")

                # Embed and insert each chunk
                for i, chunk in enumerate(chunks):
                    pct = 10 + int(85 * (i + 1) / len(chunks))
                    progress.progress(pct, text=f"Embedding chunk {i+1}/{len(chunks)}...")

                    embedding = rag.embed_text(chunk)
                    if embedding is None:
                        result["errors"].append(f"Failed to embed chunk {i+1}")
                        continue

                    doc_id = st.session_state.vector_store.insert_document(doc_title, chunk, embedding)
                    result["doc_ids"].append(doc_id)
                    result["chunks_created"] += 1
                    result["embedding_dim"] = len(embedding)

                progress.progress(100, text="Done!")

            # ── Success summary ─────────────────────────────────
            if result["chunks_created"] > 0:
                st.success(f"✅ Ingested **{result['chunks_created']}** chunks from \"{doc_title}\" ({result['embedding_dim']}D embeddings)")
            if result["errors"]:
                for err in result["errors"]:
                    st.warning(err)

    # ── Document List ───────────────────────────────────────────
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown("### Indexed Documents")

    vs = st.session_state.vector_store
    titles = vs.get_unique_titles()

    if not titles:
        st.info("No documents indexed yet. Upload or paste text above.")
    else:
        for title in titles:
            chunk_ids = vs.get_chunks_by_title(title)
            with st.expander(f"📄 **{title}**  —  {len(chunk_ids)} chunks", expanded=False):
                for cid in chunk_ids:
                    doc = vs.documents.get(cid)
                    if doc:
                        st.markdown(f"""
                        <div class="result-card">
                            <span class="result-rank">#{cid}</span>
                            <span style="font-size:0.8rem; opacity:0.5;">{len(doc['chunk_text'].split())} words</span>
                            <div class="result-text">{doc['chunk_text'][:300]}{'…' if len(doc['chunk_text']) > 300 else ''}</div>
                        </div>
                        """, unsafe_allow_html=True)

                if st.button(f"🗑️ Delete \"{title}\"", key=f"del_{title}"):
                    for cid in chunk_ids:
                        vs.delete_document(cid)
                    st.rerun()


# =================================================================
#  TAB 2 — Vector Search
# =================================================================

with tab2:
    st.markdown("### Vector Similarity Search")
    st.caption("Embed your query → search with your chosen algorithm and metric → inspect results.")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    col_query, col_config = st.columns([2, 1])

    with col_query:
        search_query = st.text_input(
            "Search Query",
            placeholder="e.g. 'What is dynamic programming?'",
            key="search_query",
        )

    with col_config:
        search_algo = st.selectbox(
            "Algorithm",
            ["hnsw", "kdtree", "bruteforce"],
            format_func=lambda x: {"hnsw": "⚡ HNSW (Approximate)", "kdtree": "🌳 KD-Tree (Exact*)", "bruteforce": "🔨 Brute Force (Exact)"}[x],
            key="search_algo",
        )
        search_metric = st.selectbox(
            "Distance Metric",
            ["cosine", "euclidean", "manhattan"],
            format_func=lambda x: {"cosine": "📐 Cosine", "euclidean": "📏 Euclidean (L2)", "manhattan": "🏙️ Manhattan (L1)"}[x],
            key="search_metric",
        )
        search_k = st.slider("Top-K Results", 1, 10, 5, key="search_k")

    # ── Search Button ───────────────────────────────────────────
    if st.button("🔍  Search", type="primary", use_container_width=True, key="btn_search"):
        if not search_query:
            st.warning("Enter a search query.")
        elif st.session_state.vector_store.stats()["document_count"] == 0:
            st.warning("No documents indexed. Go to Tab 1 to add documents.")
        elif not rag.check_ollama():
            st.error("Ollama is not running.")
        else:
            with st.spinner("Embedding query and searching..."):
                # Embed the query
                query_emb = rag.embed_text(search_query)
                if query_emb is None:
                    st.error("Failed to embed query.")
                else:
                    results, latency = st.session_state.vector_store.search(
                        query_emb, k=search_k, algorithm=search_algo, metric=search_metric
                    )

                    # ── Embedding Info ──────────────────────────
                    st.markdown(f"""
                    <div class="pipeline-step step-b">
                        <div class="step-label">Embedding</div>
                        <div class="step-title">🧮 {len(query_emb)}D vector via {rag.EMBED_MODEL}</div>
                        <code style="font-size:0.75rem; opacity:0.6;">[{', '.join(f'{v:.4f}' for v in query_emb[:6])}…]</code>
                    </div>
                    """, unsafe_allow_html=True)

                    # ── Latency & algorithm info ────────────────
                    algo_labels = {"hnsw": "HNSW", "kdtree": "KD-Tree", "bruteforce": "Brute Force"}
                    st.markdown(f"""
                    <div class="metric-row">
                        <div class="metric-card">
                            <div class="metric-value">{latency:,}</div>
                            <div class="metric-label">Latency (μs)</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-value">{len(results)}</div>
                            <div class="metric-label">Results Found</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-value" style="font-size:1.2rem;">{algo_labels.get(search_algo, search_algo)}</div>
                            <div class="metric-label">Algorithm</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # ── Results ─────────────────────────────────
                    if not results:
                        st.info("No results found.")
                    else:
                        for i, r in enumerate(results):
                            st.markdown(f"""
                            <div class="result-card">
                                <span class="result-rank">#{i + 1}</span>
                                <span class="result-distance">distance: {r['distance']:.6f}</span>
                                <div class="result-title">📄 {r['title']}</div>
                                <div class="result-text">{r['chunk_text'][:400]}{'…' if len(r['chunk_text']) > 400 else ''}</div>
                            </div>
                            """, unsafe_allow_html=True)


# =================================================================
#  TAB 3 — RAG Chat
# =================================================================

with tab3:
    st.markdown("### RAG Chat — Full Pipeline Visible")
    st.caption("Ask a question → see every step: embedding, retrieval, prompt construction, and answer generation.")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    # ── Chat Settings ───────────────────────────────────────────
    col_chat_cfg1, col_chat_cfg2, col_chat_cfg3 = st.columns(3)
    with col_chat_cfg1:
        chat_k = st.slider("Top-K chunks", 1, 10, 3, key="chat_k")
    with col_chat_cfg2:
        chat_algo = st.selectbox(
            "Algorithm",
            ["hnsw", "kdtree", "bruteforce"],
            format_func=lambda x: {"hnsw": "⚡ HNSW", "kdtree": "🌳 KD-Tree", "bruteforce": "🔨 Brute Force"}[x],
            key="chat_algo",
        )
    with col_chat_cfg3:
        chat_metric = st.selectbox(
            "Metric",
            ["cosine", "euclidean", "manhattan"],
            key="chat_metric",
        )

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    # ── Display Conversation History ────────────────────────────
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🧠"):
                # Show the full pipeline for this response
                data = msg.get("pipeline_data", {})

                if data:
                    # Step A: Question
                    st.markdown(f"""
                    <div class="pipeline-step step-a">
                        <div class="step-label">Step A — Question</div>
                        <div class="step-title">🔤 {data.get('question', '')}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Step B: Embedding
                    st.markdown(f"""
                    <div class="pipeline-step step-b">
                        <div class="step-label">Step B — Embedding</div>
                        <div class="step-title">🧮 {data.get('embedding_dim', '?')}D vector via {data.get('embed_model', '?')}</div>
                        <code style="font-size:0.72rem; opacity:0.5;">[{', '.join(str(v) for v in data.get('embedding_preview', []))}…]</code>
                    </div>
                    """, unsafe_allow_html=True)

                    # Step C: Retrieved Chunks
                    chunks = data.get("retrieved_chunks", [])
                    st.markdown(f"""
                    <div class="pipeline-step step-c">
                        <div class="step-label">Step C — Retrieved Chunks ({len(chunks)} found, {data.get('algorithm', '?')}, {data.get('search_latency_us', 0):,}μs)</div>
                    </div>
                    """, unsafe_allow_html=True)

                    for i, chunk in enumerate(chunks):
                        with st.expander(f"Chunk {i+1} — distance: {chunk['distance']:.6f} — {chunk['title']}", expanded=False):
                            st.text(chunk["chunk_text"][:500])

                    # Step D: Prompt (collapsible)
                    with st.expander("📝 Step D — Prompt Sent to LLM", expanded=False):
                        st.code(data.get("prompt", ""), language=None)

                    # Step E: Answer
                    st.markdown(f"""
                    <div class="pipeline-step step-e">
                        <div class="step-label">Step E — Answer ({data.get('gen_model', '?')})</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.write(msg["content"])

                if data and data.get("error"):
                    st.error(data["error"])

    # ── Chat Input ──────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about your documents...", key="chat_input"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.write(prompt)

        # Check prerequisites
        if st.session_state.vector_store.stats()["document_count"] == 0:
            err_msg = "⚠️ No documents indexed. Please go to the Document Ingestion tab first."
            st.session_state.messages.append({"role": "assistant", "content": err_msg, "pipeline_data": {}})
            with st.chat_message("assistant", avatar="🧠"):
                st.warning(err_msg)
        elif not rag.check_ollama():
            err_msg = "⚠️ Ollama is not running. Start it with `ollama serve`."
            st.session_state.messages.append({"role": "assistant", "content": err_msg, "pipeline_data": {}})
            with st.chat_message("assistant", avatar="🧠"):
                st.error(err_msg)
        else:
            with st.chat_message("assistant", avatar="🧠"):
                with st.spinner("Running RAG pipeline..."):
                    result = rag.query(
                        prompt,
                        st.session_state.vector_store,
                        k=chat_k,
                        algorithm=chat_algo,
                        metric=chat_metric,
                    )

                # Show full pipeline
                st.markdown(f"""
                <div class="pipeline-step step-a">
                    <div class="step-label">Step A — Question</div>
                    <div class="step-title">🔤 {result['question']}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="pipeline-step step-b">
                    <div class="step-label">Step B — Embedding</div>
                    <div class="step-title">🧮 {result['embedding_dim']}D vector via {result['embed_model']}</div>
                    <code style="font-size:0.72rem; opacity:0.5;">[{', '.join(str(v) for v in result['embedding_preview'])}…]</code>
                </div>
                """, unsafe_allow_html=True)

                chunks = result["retrieved_chunks"]
                st.markdown(f"""
                <div class="pipeline-step step-c">
                    <div class="step-label">Step C — Retrieved Chunks ({len(chunks)} found, {result['algorithm']}, {result['search_latency_us']:,}μs)</div>
                </div>
                """, unsafe_allow_html=True)
                for i, chunk in enumerate(chunks):
                    with st.expander(f"Chunk {i+1} — distance: {chunk['distance']:.6f} — {chunk['title']}", expanded=(i == 0)):
                        st.text(chunk["chunk_text"][:500])

                with st.expander("📝 Step D — Prompt Sent to LLM", expanded=False):
                    st.code(result["prompt"], language=None)

                st.markdown(f"""
                <div class="pipeline-step step-e">
                    <div class="step-label">Step E — Answer ({result['gen_model']})</div>
                </div>
                """, unsafe_allow_html=True)
                st.write(result["answer"])

                if result.get("error"):
                    st.error(result["error"])

                # Store in history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "pipeline_data": result,
                })

    # Clear chat button
    if st.session_state.messages:
        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat History", key="btn_clear_chat"):
            st.session_state.messages = []
            st.rerun()


# =================================================================
#  TAB 4 — Algorithm Comparison
# =================================================================

with tab4:
    st.markdown("### Algorithm Comparison & Benchmark")
    st.caption("Run the same query on HNSW, KD-Tree, and Brute Force — compare latency, results, and recall.")

    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    col_bench_q, col_bench_cfg = st.columns([2, 1])
    with col_bench_q:
        bench_query = st.text_input(
            "Benchmark Query",
            placeholder="e.g. 'Explain how binary search works'",
            key="bench_query",
        )
    with col_bench_cfg:
        bench_metric = st.selectbox("Metric", ["cosine", "euclidean", "manhattan"], key="bench_metric")
        bench_k = st.slider("Top-K", 1, 10, 5, key="bench_k")

    if st.button("⚡ Run Benchmark", type="primary", use_container_width=True, key="btn_bench"):
        if not bench_query:
            st.warning("Enter a benchmark query.")
        elif st.session_state.vector_store.stats()["document_count"] == 0:
            st.warning("No documents indexed.")
        elif not rag.check_ollama():
            st.error("Ollama is not running.")
        else:
            with st.spinner("Embedding query and benchmarking all algorithms..."):
                query_emb = rag.embed_text(bench_query)
                if query_emb is None:
                    st.error("Failed to embed query.")
                else:
                    bench = st.session_state.vector_store.benchmark(query_emb, k=bench_k, metric=bench_metric)

                    # Store in history
                    bench["query"] = bench_query
                    bench["metric"] = bench_metric
                    bench["k"] = bench_k
                    st.session_state.benchmarks.append(bench)

            # ── Latency Comparison ──────────────────────────────
            st.markdown("#### ⏱️ Latency Comparison")

            hnsw_us = bench["hnsw"]["latency_us"]
            kdt_us = bench["kdtree"]["latency_us"]
            bf_us = bench["bruteforce"]["latency_us"]
            max_us = max(hnsw_us, kdt_us, bf_us, 1)

            st.markdown(f"""
            <div class="bench-bar-container">
                <div class="bench-label">
                    <span>⚡ HNSW (Approximate)</span>
                    <span style="font-family: 'JetBrains Mono'; color: #667eea;">{hnsw_us:,} μs</span>
                </div>
                <div class="bench-bar-bg">
                    <div class="bench-bar bench-bar-hnsw" style="width: {max(hnsw_us / max_us * 100, 2):.1f}%;">{hnsw_us:,}μs</div>
                </div>
            </div>
            <div class="bench-bar-container">
                <div class="bench-label">
                    <span>🌳 KD-Tree (Exact*)</span>
                    <span style="font-family: 'JetBrains Mono'; color: #4facfe;">{kdt_us:,} μs</span>
                </div>
                <div class="bench-bar-bg">
                    <div class="bench-bar bench-bar-kdtree" style="width: {max(kdt_us / max_us * 100, 2):.1f}%;">{kdt_us:,}μs</div>
                </div>
            </div>
            <div class="bench-bar-container">
                <div class="bench-label">
                    <span>🔨 Brute Force (Exact)</span>
                    <span style="font-family: 'JetBrains Mono'; color: #f093fb;">{bf_us:,} μs</span>
                </div>
                <div class="bench-bar-bg">
                    <div class="bench-bar bench-bar-brute" style="width: {max(bf_us / max_us * 100, 2):.1f}%;">{bf_us:,}μs</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Speedup Ratios ──────────────────────────────────
            st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
            st.markdown("#### 🏎️ Speedup vs Brute Force")

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                hnsw_speedup = bf_us / max(hnsw_us, 1)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{hnsw_speedup:.1f}×</div>
                    <div class="metric-label">HNSW Speedup</div>
                </div>
                """, unsafe_allow_html=True)
            with col_s2:
                kdt_speedup = bf_us / max(kdt_us, 1)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{kdt_speedup:.1f}×</div>
                    <div class="metric-label">KD-Tree Speedup</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Result Overlap (Recall) ─────────────────────────
            st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
            st.markdown("#### 🎯 Result Overlap (Recall vs Brute Force)")
            st.caption("Brute Force is the ground truth. Overlap shows how many of the exact results each algorithm found.")

            overlap = bench["overlap"]
            hnsw_recall = overlap["hnsw_vs_bf"]
            kdt_recall = overlap["kdt_vs_bf"]

            col_o1, col_o2 = st.columns(2)
            with col_o1:
                cls = "overlap-full" if hnsw_recall == 1.0 else ("overlap-partial" if hnsw_recall > 0 else "overlap-none")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{hnsw_recall * 100:.0f}%</div>
                    <div class="metric-label">HNSW Recall</div>
                    <div style="margin-top:0.3rem;">
                        <span class="overlap-badge {cls}">{'✓ Exact Match' if hnsw_recall == 1.0 else ('Partial' if hnsw_recall > 0 else 'No Overlap')}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_o2:
                cls = "overlap-full" if kdt_recall == 1.0 else ("overlap-partial" if kdt_recall > 0 else "overlap-none")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{kdt_recall * 100:.0f}%</div>
                    <div class="metric-label">KD-Tree Recall</div>
                    <div style="margin-top:0.3rem;">
                        <span class="overlap-badge {cls}">{'✓ Exact Match' if kdt_recall == 1.0 else ('Partial' if kdt_recall > 0 else 'No Overlap')}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Side-by-Side Results ────────────────────────────
            st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
            st.markdown("#### 📋 Side-by-Side Results")

            cols = st.columns(3)
            algo_names = ["hnsw", "kdtree", "bruteforce"]
            algo_labels = {"hnsw": "⚡ HNSW", "kdtree": "🌳 KD-Tree", "bruteforce": "🔨 Brute Force"}

            for col, algo in zip(cols, algo_names):
                with col:
                    st.markdown(f"**{algo_labels[algo]}**")
                    st.caption(f"Latency: {bench[algo]['latency_us']:,} μs")
                    for i, r in enumerate(bench[algo]["results"]):
                        st.markdown(f"""
                        <div class="result-card" style="padding:0.7rem 0.9rem;">
                            <span class="result-rank">#{i+1}</span>
                            <span class="result-distance">{r['distance']:.6f}</span>
                            <div class="result-text" style="font-size:0.78rem;">{r['chunk_text'][:150]}…</div>
                        </div>
                        """, unsafe_allow_html=True)

    # ── Index Statistics ────────────────────────────────────────
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    st.markdown("#### 📈 Index Statistics")

    idx_stats = st.session_state.vector_store.stats()

    col_st1, col_st2, col_st3, col_st4 = st.columns(4)
    with col_st1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{idx_stats['document_count']}</div>
            <div class="metric-label">Total Chunks</div>
        </div>
        """, unsafe_allow_html=True)
    with col_st2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(st.session_state.vector_store.get_unique_titles())}</div>
            <div class="metric-label">Documents</div>
        </div>
        """, unsafe_allow_html=True)
    with col_st3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{idx_stats['embedding_dims'] or '—'}</div>
            <div class="metric-label">Dimensions</div>
        </div>
        """, unsafe_allow_html=True)
    with col_st4:
        layers = idx_stats['hnsw_top_layer'] + 1 if idx_stats['hnsw_top_layer'] >= 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{layers}</div>
            <div class="metric-label">HNSW Layers</div>
        </div>
        """, unsafe_allow_html=True)

    # HNSW layer distribution
    if idx_stats["hnsw_nodes_per_layer"]:
        st.markdown("**HNSW Layer Distribution**")
        st.caption("Most nodes live at Layer 0. Higher layers have exponentially fewer nodes — this is the 'highway' structure.")
        layer_data = {f"Layer {i}": count for i, count in enumerate(idx_stats["hnsw_nodes_per_layer"]) if count > 0}
        st.bar_chart(layer_data)

    # ── Interview Explanation ───────────────────────────────────
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
    with st.expander("🎓 Interview Explanation — Why This Comparison Matters", expanded=False):
        st.markdown("""
**Brute Force** is the ground truth — it computes distance to every single vector. O(N·d) time, 100% recall, but doesn't scale.

**HNSW** builds a multilayer navigable graph. Upper layers have few nodes with long-range connections (highway), lower layers have all nodes with short-range connections (local roads). Search starts at the top and zooms in. O(log N) average time, near-perfect recall.

**KD-Tree** partitions space by splitting on one dimension at a time (cycling through all dimensions). Works great in low dimensions (2D-20D) but degrades badly in high dimensions (768D) because the pruning condition `abs(diff) < best_distance` rarely triggers — almost every branch needs to be explored.

**Key Interview Insight**: HNSW dominates in high-dimensional settings because its graph structure captures semantic neighborhoods directly, unlike KD-Tree which relies on axis-aligned splits that become meaningless in 768D space.

**Recall**: If HNSW returns the same results as Brute Force, recall = 100%. This means the approximate search found the exact answer. HNSW typically achieves >95% recall with 10-100× speedup.
        """)

    # ── Benchmark History ───────────────────────────────────────
    if st.session_state.benchmarks:
        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)
        st.markdown("#### 📜 Benchmark History")
        for i, b in enumerate(reversed(st.session_state.benchmarks)):
            with st.expander(f"Run {len(st.session_state.benchmarks) - i}: \"{b.get('query', '?')}\" ({b.get('metric', '?')}, k={b.get('k', '?')})", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.metric("HNSW", f"{b['hnsw']['latency_us']:,} μs")
                c2.metric("KD-Tree", f"{b['kdtree']['latency_us']:,} μs")
                c3.metric("Brute Force", f"{b['bruteforce']['latency_us']:,} μs")
