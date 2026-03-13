"""
Project RAG Chat — FastAPI backend
Indexes source code from portfolio projects and answers questions via Groq LLM.
"""
import os, re, json, logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import pickle
import hashlib
import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from groq import Groq
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────── CONFIG ───────────────────────────
BASE = Path(__file__).parent.parent   # d:/Resume_Projects/

PROJECTS = {
    "medibot": {
        "name": "MediBot",
        "emoji": "🩺",
        "desc": "Medical PDF chat assistant using RAG + FAISS + Groq",
        "path": BASE / "MediBot",
        "color": "#8b5cf6",
        "exts": {".py", ".txt", ".md"},
        "report": "medibot_report.html",
        "extra_files": ["medibot_report.html"],
    },
    "mohan-ai": {
        "name": "Mohan-AI",
        "emoji": "🤖",
        "desc": "Full-stack multi-model chat platform (FastAPI + Vanilla JS)",
        "path": BASE / "Mohan-AI",
        "color": "#2563eb",
        "exts": {".py", ".txt", ".md", ".js", ".html"},
        "exclude_files": {"styles.css"},
        "report": "mohan_ai_report.html",
        "extra_files": ["mohan_ai_report.html"],
    },
    "legal": {
        "name": "LegalEase AI",
        "emoji": "⚖️",
        "desc": "Multi-case legal analysis: OCR, voice I/O, auth, RAG",
        "path": BASE / "Legal-Case-Assistance",
        "color": "#f78166",
        "exts": {".py", ".txt", ".md"},
        "report": "legal_report.html",
        "extra_files": ["legal_report.html"],
    },
    "vibecode": {
        "name": "Vibecode",
        "emoji": "⚡",
        "desc": "AI-powered code editor with agent, WebSocket execution, Groq LLM",
        "path": BASE / "vibecode",
        "color": "#3fb950",
        "exts": {".py", ".txt", ".md", ".js", ".html"},
        "exclude_files": {"lucide.js", "style.css"},
        "report": "vibecode_report.html",
        "extra_files": ["vibecode_report.html"],
    },
}

MODELS = [
    {"id": "llama-3.3-70b-versatile",                    "name": "Llama 3.3 · 70B Versatile",          "ctx": "100K"},
    {"id": "llama-3.1-8b-instant",                       "name": "Llama 3.1 · 8B Instant",             "ctx": "500K"},
    {"id": "meta-llama/llama-4-scout-17b-16e-instruct",  "name": "Llama 4 Scout · 17B",                "ctx": "500K"},
    {"id": "moonshotai/kimi-k2-instruct",                "name": "Kimi K2 Instruct",                   "ctx": "300K"},
    {"id": "openai/gpt-oss-120b",                        "name": "GPT OSS · 120B",                     "ctx": "200K"},
    {"id": "openai/gpt-oss-20b",                         "name": "GPT OSS · 20B",                      "ctx": "200K"},
    {"id": "qwen/qwen3-32b",                             "name": "Qwen3 · 32B",                        "ctx": "500K"},
    {"id": "groq/compound",                              "name": "Groq Compound",                      "ctx": "70K"},
    {"id": "groq/compound-mini",                         "name": "Groq Compound Mini",                 "ctx": "70K"},
    {"id": "allam-2-7b",                                 "name": "ALLaM 2 · 7B",                       "ctx": "500K"},
]

CHUNK_SIZE    = 900
CHUNK_OVERLAP = 180
TOP_K         = 5
MAX_FILE_KB   = 200   # raised — HTML reports are ~85 KB before stripping

# ─────────────────────────── TEXT UTILS ───────────────────────────
def strip_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]): tag.decompose()
    return re.sub(r"\s{3,}", "\n\n", soup.get_text(" "))

def read_file(path: Path) -> Optional[str]:
    try:
        if path.stat().st_size > MAX_FILE_KB * 1024:
            log.info(f"  skip (too large): {path.name}")
            return None
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix == ".html":
            return strip_html(raw)
        return raw
    except Exception as e:
        log.warning(f"  cannot read {path}: {e}")
        return None

def chunk_text(text: str, source: str):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end].strip()
        if len(piece) > 120:
            chunks.append({"text": piece, "source": source})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

# ─────────────────────────── RAG ENGINE ───────────────────────────
def _fingerprint(files: list[Path]) -> str:
    """SHA1 of all file mtimes + sizes — changes when source files are edited."""
    h = hashlib.sha1()
    for f in sorted(files):
        try:
            st = f.stat()
            h.update(f"{f}:{st.st_mtime}:{st.st_size}".encode())
        except OSError:
            pass
    return h.hexdigest()

class ProjectIndex:
    def __init__(self, project_id: str, meta: dict):
        self.id     = project_id
        self.meta   = meta
        self.chunks : list[dict] = []
        self.index  : Optional[faiss.IndexFlatIP] = None
        self._load_or_build()

    def _cache_paths(self):
        return CACHE_DIR / f"{self.id}.index", CACHE_DIR / f"{self.id}.pkl"

    def _collect_files(self) -> list[Path]:
        base = self.meta["path"]
        if "include_files" in self.meta:
            files = [base / f for f in self.meta["include_files"] if (base / f).exists()]
        else:
            excluded = self.meta.get("exclude_files", set())
            files = []
            for ext in self.meta["exts"]:
                for f in base.rglob(f"*{ext}"):
                    if ".git" not in f.parts and "__pycache__" not in f.parts and f.name not in excluded:
                        files.append(f)
        # Append extra files (e.g. HTML reports stored at BASE level)
        for ef in self.meta.get("extra_files", []):
            p = BASE / ef
            if p.exists() and p not in files:
                files.append(p)
        return files

    def _load_or_build(self):
        idx_path, pkl_path = self._cache_paths()
        files = self._collect_files()
        fp = _fingerprint(files)

        # ── Try loading from disk cache ──
        if idx_path.exists() and pkl_path.exists():
            with open(pkl_path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("fingerprint") == fp:
                self.chunks = cached["chunks"]
                self.index  = faiss.read_index(str(idx_path))
                log.info(f"[{self.id}] loaded from cache — {len(self.chunks)} chunks")
                return

        # ── Build fresh (embedder needed) ──
        log.info(f"[{self.id}] cache miss — embedding {len(files)} files…")
        embedder = _get_embedder()
        for f in files:
            content = read_file(f)
            if not content:
                continue
            source = str(f.relative_to(BASE)) if f.is_relative_to(BASE) else f.name
            self.chunks.extend(chunk_text(content, source))
        if not self.chunks:
            log.warning(f"[{self.id}] no chunks — check paths")
            return
        vecs = embedder.encode([c["text"] for c in self.chunks],
                               show_progress_bar=False, batch_size=64)
        vecs = np.array(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

        # ── Persist to disk ──
        faiss.write_index(self.index, str(idx_path))
        with open(pkl_path, "wb") as f:
            pickle.dump({"fingerprint": fp, "chunks": self.chunks}, f)
        log.info(f"[{self.id}] indexed & cached — {len(self.chunks)} chunks")

    def search(self, query_vec: np.ndarray, k: int = TOP_K) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = query_vec.reshape(1, -1).astype("float32")
        faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, self.index.ntotal))
        return [
            {**self.chunks[idx], "score": float(score)}
            for score, idx in zip(scores[0], ids[0])
            if idx >= 0 and score > 0.05
        ]

# Embedder is loaded lazily — only when a cache miss requires re-embedding
_embedder: Optional[SentenceTransformer] = None

def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        log.info("Loading embedding model (one-time)…")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder

class RAGEngine:
    def __init__(self):
        self.indices: dict[str, ProjectIndex] = {}
        for pid, meta in PROJECTS.items():
            self.indices[pid] = ProjectIndex(pid, meta)
        log.info("All projects ready.")

    def query(self, project_id: str, question: str) -> list[dict]:
        idx = self.indices.get(project_id)
        if not idx:
            return []
        vec = _get_embedder().encode([question], show_progress_bar=False)[0]
        return idx.search(np.array(vec))

# ─────────────────────────── SCHEMAS ───────────────────────────
class ChatMessage(BaseModel):
    role: str       # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    project_id: str
    model_id: str
    message: str
    api_key: str
    history: list[ChatMessage] = []

# ─────────────────────────── APP ───────────────────────────
rag: Optional[RAGEngine] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag
    rag = RAGEngine()
    yield

app = FastAPI(title="Project RAG Chat", lifespan=lifespan)

# ── Routes ──
@app.get("/api/projects")
def get_projects():
    return [
        {
            "id":     pid,
            "name":   meta["name"],
            "emoji":  meta["emoji"],
            "desc":   meta["desc"],
            "color":  meta["color"],
            "chunks": len(rag.indices[pid].chunks) if rag else 0,
            "report": meta.get("report"),   # e.g. "medibot_report.html"
        }
        for pid, meta in PROJECTS.items()
    ]

@app.get("/reports/{filename}")
def serve_report(filename: str):
    """Serve project HTML report files stored at BASE level."""
    # Only allow the known report filenames — no path traversal
    allowed = {meta.get("report") for meta in PROJECTS.values() if meta.get("report")}
    if filename not in allowed:
        raise HTTPException(404, "Report not found")
    path = BASE / filename
    if not path.exists():
        raise HTTPException(404, "Report file missing")
    return FileResponse(str(path), media_type="text/html")

@app.get("/api/models")
def get_models():
    return MODELS

@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.api_key:
        raise HTTPException(400, "Groq API key is required")
    if req.project_id not in PROJECTS:
        raise HTTPException(400, f"Unknown project: {req.project_id}")

    # 1. Retrieve context
    chunks = rag.query(req.project_id, req.message)
    context = "\n\n---\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in chunks
    ) if chunks else "No relevant context found in the project files."

    project_name = PROJECTS[req.project_id]["name"]

    system_prompt = f"""You are an expert technical assistant helping a developer prepare for software engineering interviews.
You are ONLY answering questions about the project "{project_name}". Do NOT reference or discuss any other project.
Use the retrieved source code/documentation context below to give precise, technical answers.
Reference actual filenames, functions, and code snippets when relevant.
If the context does not fully cover the question, answer from your knowledge of the technologies and patterns used in this project.

=== Source code context for "{project_name}" ===
{context}
=================================================
"""

    # 2. Build message list (last 8 turns to stay within context)
    messages = [{"role": "system", "content": system_prompt}]
    for m in req.history[-8:]:
        messages.append({"role": m.role, "content": m.content})
    messages.append({"role": "user", "content": req.message})

    # 3. Call Groq
    try:
        client = Groq(api_key=req.api_key)
        resp = client.chat.completions.create(
            model=req.model_id,
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        raise HTTPException(500, str(e))

    return {
        "response": answer,
        "sources": [{"file": c["source"], "score": round(c["score"], 3)} for c in chunks],
    }

@app.get("/api/config")
def get_config():
    """Expose env-based API key so the frontend can pre-fill it."""
    return {"groq_api_key": os.getenv("GROQ_API_KEY", "")}

@app.get("/health")
def health():
    return {"status": "ok", "projects": list(PROJECTS.keys())}

# Serve frontend
app.mount("/", StaticFiles(directory=str(Path(__file__).parent), html=True), name="static")
