/**
 * VectorDB — Node.js Backend Server
 * 
 * Architecture:
 *   [Browser] <-> [Node.js Express :8080] <-> [Python child process (stdin/stdout)]
 *                                          <-> [Ollama :11434]
 * 
 * Node.js handles:
 *   - Serving the frontend (index.html)
 *   - All REST API endpoints
 *   - Communicating with Ollama for embeddings + LLM generation
 *   - Spawning Python engine as a child process (IPC via JSON)
 * 
 * Python handles:
 *   - HNSW graph construction and search (pure Python + NumPy)
 *   - KD-Tree and BruteForce search
 *   - Distance metrics (NumPy vectorized)
 *   - Document vector indexing
 */

require('dotenv').config();
const express = require('express');
const cors = require('cors');
const axios = require('axios');
const path = require('path');
const { spawn } = require('child_process');
const readline = require('readline');

const app = express();
app.use(cors());
app.use(express.json({ limit: '10mb' }));

// ── Configuration from .env ───────────────────────────────────
const PORT = process.env.PORT || 8080;
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434';
const EMBED_MODEL = process.env.EMBED_MODEL || 'nomic-embed-text';
const GEN_MODEL = process.env.GEN_MODEL || 'llama3.2';

// ── Python Engine (Child Process IPC) ─────────────────────────
let pyProcess = null;
let pyReady = false;
let requestQueue = [];
let currentResolve = null;

function startPythonEngine() {
    const enginePath = path.join(__dirname, 'engine', 'engine_process.py');
    pyProcess = spawn('python', [enginePath], {
        stdio: ['pipe', 'pipe', 'pipe'],
        cwd: path.join(__dirname, 'engine')
    });

    const rl = readline.createInterface({ input: pyProcess.stdout });

    rl.on('line', (line) => {
        try {
            const data = JSON.parse(line);
            if (data.ready) {
                pyReady = true;
                console.log(`  ✓ Python engine: ${data.demoVectors} demo vectors loaded`);
                processQueue();
                return;
            }
            if (currentResolve) {
                const resolve = currentResolve;
                currentResolve = null;
                resolve(data);
                processQueue();
            }
        } catch (e) {
            console.error('Python parse error:', e.message);
        }
    });

    pyProcess.stderr.on('data', (data) => {
        // Suppress Python warnings, only show real errors
        const msg = data.toString().trim();
        if (msg && !msg.includes('WARNING')) {
            console.error('Python:', msg);
        }
    });

    pyProcess.on('close', (code) => {
        console.error(`Python engine exited with code ${code}`);
        pyReady = false;
        // Reject pending requests
        if (currentResolve) {
            currentResolve({ error: 'Python engine crashed' });
            currentResolve = null;
        }
        requestQueue.forEach(({ resolve }) => resolve({ error: 'Python engine crashed' }));
        requestQueue = [];
    });
}

function processQueue() {
    if (currentResolve || requestQueue.length === 0 || !pyReady) return;
    const { msg, resolve } = requestQueue.shift();
    currentResolve = resolve;
    pyProcess.stdin.write(JSON.stringify(msg) + '\n');
}

function callEngine(action, params = {}) {
    return new Promise((resolve) => {
        if (!pyReady) {
            requestQueue.push({ msg: { action, params }, resolve });
            return;
        }
        if (currentResolve) {
            requestQueue.push({ msg: { action, params }, resolve });
            return;
        }
        currentResolve = resolve;
        pyProcess.stdin.write(JSON.stringify({ action, params }) + '\n');
    });
}

// ── Ollama API Helpers ────────────────────────────────────────
async function ollamaEmbed(text) {
    const res = await axios.post(`${OLLAMA_URL}/api/embeddings`, {
        model: EMBED_MODEL, prompt: text
    }, { timeout: 30000 });
    return res.data.embedding;
}

async function ollamaGenerate(prompt) {
    const res = await axios.post(`${OLLAMA_URL}/api/generate`, {
        model: GEN_MODEL, prompt, stream: false
    }, { timeout: 180000 });
    return res.data.response;
}

async function ollamaIsAvailable() {
    try {
        const res = await axios.get(`${OLLAMA_URL}/api/tags`, { timeout: 2000 });
        return res.status === 200;
    } catch { return false; }
}

// ── Serve frontend ────────────────────────────────────────────
app.get('/', (req, res) => res.sendFile(path.join(__dirname, 'public', 'index.html')));
app.use(express.static(path.join(__dirname, 'public')));

// ════════════════════════════════════════════════════════════
//  DEMO VECTOR ENDPOINTS — proxy to Python engine
// ════════════════════════════════════════════════════════════

app.get('/search', async (req, res) => {
    try {
        const v = req.query.v ? req.query.v.split(',').map(Number) : [];
        const data = await callEngine('search', {
            v, k: parseInt(req.query.k || '5'),
            metric: req.query.metric || 'cosine',
            algo: req.query.algo || 'hnsw'
        });
        res.json(data);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/insert', async (req, res) => {
    try {
        const data = await callEngine('insert', req.body);
        res.json(data);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.delete('/delete/:id', async (req, res) => {
    try {
        const data = await callEngine('delete', { id: parseInt(req.params.id) });
        res.json(data);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/items', async (req, res) => {
    try {
        const data = await callEngine('items');
        res.json(data);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/benchmark', async (req, res) => {
    try {
        const v = req.query.v ? req.query.v.split(',').map(Number) : [];
        const data = await callEngine('benchmark', {
            v, k: parseInt(req.query.k || '5'),
            metric: req.query.metric || 'cosine'
        });
        res.json(data);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/hnsw-info', async (req, res) => {
    try { res.json(await callEngine('hnsw_info')); }
    catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/stats', async (req, res) => {
    try { res.json(await callEngine('stats')); }
    catch (err) { res.status(500).json({ error: err.message }); }
});

// ════════════════════════════════════════════════════════════
//  DOCUMENT + RAG ENDPOINTS
// ════════════════════════════════════════════════════════════

app.post('/doc/insert', async (req, res) => {
    try {
        const { title, text } = req.body;
        if (!title || !text) return res.json({ error: 'need title and text' });

        // Chunk text via Python
        const chunkResult = await callEngine('chunk', { text });
        const chunks = chunkResult.chunks;

        // Embed each chunk via Ollama
        const embeddedChunks = [];
        for (let i = 0; i < chunks.length; i++) {
            let embedding;
            try { embedding = await ollamaEmbed(chunks[i]); }
            catch { return res.json({ error: 'Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2' }); }
            embeddedChunks.push({
                title: chunks.length > 1 ? `${title} [${i + 1}/${chunks.length}]` : title,
                text: chunks[i], embedding
            });
        }

        // Insert into Python engine
        const result = await callEngine('doc_insert_batch', { chunks: embeddedChunks });
        res.json(result);
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.delete('/doc/delete/:id', async (req, res) => {
    try { res.json(await callEngine('doc_delete', { id: parseInt(req.params.id) })); }
    catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/doc/list', async (req, res) => {
    try { res.json(await callEngine('doc_list')); }
    catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/doc/search', async (req, res) => {
    try {
        const { question, k = 3 } = req.body;
        if (!question) return res.json({ error: 'need question' });
        let qEmb;
        try { qEmb = await ollamaEmbed(question); }
        catch { return res.json({ error: 'Ollama unavailable' }); }
        res.json(await callEngine('doc_search', { embedding: qEmb, k }));
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/doc/ask', async (req, res) => {
    try {
        const { question, k = 3 } = req.body;
        if (!question) return res.json({ error: 'need question' });

        let qEmb;
        try { qEmb = await ollamaEmbed(question); }
        catch { return res.json({ error: 'Ollama unavailable' }); }

        const searchResult = await callEngine('doc_search', { embedding: qEmb, k });
        const contexts = searchResult.contexts || [];

        let contextStr = '';
        contexts.forEach((ctx, i) => { contextStr += `[${i + 1}] ${ctx.title}:\n${ctx.text}\n\n`; });

        const prompt = `You are a helpful assistant. Answer the user's question directly. ` +
            `Use the provided context if it contains relevant information. ` +
            `If it doesn't, just use your own general knowledge. ` +
            `IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. ` +
            `Just answer the question naturally.\n\nContext:\n${contextStr}Question: ${question}\n\nAnswer:`;

        let answer;
        try { answer = await ollamaGenerate(prompt); }
        catch { return res.json({ error: 'Ollama unavailable. Run: ollama serve' }); }

        const docStatus = await callEngine('doc_status');
        res.json({ answer, model: GEN_MODEL, contexts, docCount: docStatus.docCount });
    } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/status', async (req, res) => {
    try {
        const ollamaUp = await ollamaIsAvailable();
        const docStatus = await callEngine('doc_status');
        const stats = await callEngine('stats');
        res.json({
            ollamaAvailable: ollamaUp, embedModel: EMBED_MODEL, genModel: GEN_MODEL,
            docCount: docStatus.docCount, docDims: docStatus.docDims,
            demoDims: 16, demoCount: stats.count
        });
    } catch {
        const ollamaUp = await ollamaIsAvailable();
        res.json({
            ollamaAvailable: ollamaUp, embedModel: EMBED_MODEL, genModel: GEN_MODEL,
            docCount: 0, docDims: 0, demoDims: 16, demoCount: 0
        });
    }
});

// ════════════════════════════════════════════════════════════
//  START
// ════════════════════════════════════════════════════════════

startPythonEngine();

app.listen(PORT, () => {
    console.log('');
    console.log('═══════════════════════════════════════════════════');
    console.log('  🧠 VectorDB — Your Own AI');
    console.log(`  http://localhost:${PORT}`);
    console.log('  HNSW + KD-Tree + BruteForce (Python engine)');
    console.log(`  Ollama: ${OLLAMA_URL}`);
    console.log('═══════════════════════════════════════════════════');

    ollamaIsAvailable().then(up => {
        console.log(up
            ? `  ✓ Ollama: ONLINE (${EMBED_MODEL} + ${GEN_MODEL})`
            : '  ✗ Ollama: OFFLINE (RAG features need Ollama)');
        console.log('');
    });
});
