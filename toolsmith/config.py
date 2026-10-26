"""Central config. Paths are project-local (disk-backed), secrets come from .env."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ModuleNotFoundError:
    pass  # training/eval boxes don't need teacher keys; .env is optional there

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
CONFIGS = ROOT / "configs"
SANDBOX_SPOOL = DATA / ".sandbox"   # disk-backed scratch for code mounts (NOT /tmp: it is tmpfs here)
RAG_STORE = DATA / "rag_store"       # chromadb persistent dir
RAG_CORPUS = DATA / "corpus"         # drop documents here for ingest.py

for _d in (RAW, PROCESSED, OUTPUTS, SANDBOX_SPOOL, RAG_STORE, RAG_CORPUS):
    _d.mkdir(parents=True, exist_ok=True)

# --- Teachers (multi-teacher distillation, all OpenAI-compatible) ---
# Diverse teachers reduce single-teacher bias; traces are tagged by teacher.
GLM_API_KEY = os.environ.get("GLM_API_KEY", "")
GLM_BASE_URL = os.environ.get("GLM_BASE_URL", "https://api.z.ai/api/paas/v4")
GLM_MODEL = os.environ.get("GLM_MODEL", "glm-5.2")

GROK_API_KEY = os.environ.get("GROK_API_KEY", "")
GROK_BASE_URL = os.environ.get("GROK_BASE_URL", "https://api.x.ai/v1")
GROK_MODEL = os.environ.get("GROK_MODEL", "grok-4")


def teachers() -> list[dict]:
    """Enabled teachers (those with a key). Trace-gen round-robins over them."""
    t = []
    if GLM_API_KEY:
        t.append({"name": "glm", "base_url": GLM_BASE_URL, "key": GLM_API_KEY, "model": GLM_MODEL})
    if GROK_API_KEY:
        t.append({"name": "grok", "base_url": GROK_BASE_URL, "key": GROK_API_KEY, "model": GROK_MODEL})
    return t


# --- Specialist LLMs the student can DELEGATE subtasks to (LLM-as-a-tool) ---
# Dedicated endpoints override; otherwise fall back to available teachers.
CODER_MODEL = os.environ.get("CODER_MODEL", "")
CODER_BASE_URL = os.environ.get("CODER_BASE_URL", "")
CODER_API_KEY = os.environ.get("CODER_API_KEY", "")


def specialists() -> dict:
    """Map specialist role -> endpoint. The student's `delegate` tool routes here
    so a 0.8B can hand hard coding / deep reasoning to an expert model."""
    m: dict[str, dict] = {}
    if GROK_API_KEY:  # Grok is strong at coding + reasoning
        m["coder"] = {"base_url": GROK_BASE_URL, "key": GROK_API_KEY, "model": GROK_MODEL}
        m["reasoner"] = dict(m["coder"])
    if GLM_API_KEY:   # GLM as reasoner (and coder fallback)
        m.setdefault("reasoner", {"base_url": GLM_BASE_URL, "key": GLM_API_KEY, "model": GLM_MODEL})
        m.setdefault("coder", {"base_url": GLM_BASE_URL, "key": GLM_API_KEY, "model": GLM_MODEL})
    if CODER_API_KEY:  # dedicated coding model wins
        m["coder"] = {"base_url": CODER_BASE_URL, "key": CODER_API_KEY, "model": CODER_MODEL}
    return m

# --- Student ---
STUDENT_MODEL = os.environ.get("STUDENT_MODEL", "Qwen/Qwen3.5-0.8B")

# --- Docker sandbox ---
# A real repo mounted read-only at /work/repo in code/shell sandboxes, so
# code-search seeds (rg/ast-grep/git) have real files to find instead of empty /work.
SANDBOX_REPO = os.environ.get("TS_SANDBOX_REPO", str(DATA / "sample_repo"))
# Docker-out-of-docker: when trace-gen runs INSIDE a container that spawns sibling
# sandboxes via the host socket, bind-mount SOURCES must be HOST paths, not the
# app-container's paths. Set to the host path of DATA; empty on bare metal.
HOST_DATA = os.environ.get("TS_HOST_DATA", "")
COMPUTE_IMAGE = os.environ.get("TS_COMPUTE_IMAGE", "toolsmith-sandbox:latest")
NET_IMAGE = os.environ.get("TS_NET_IMAGE", "toolsmith-netbox:latest")
NET_POOL_SIZE = int(os.environ.get("TS_NET_POOL", "4"))
SANDBOX_TIMEOUT = int(os.environ.get("TS_SANDBOX_TIMEOUT", "20"))   # seconds per tool call
SANDBOX_MEM = os.environ.get("TS_SANDBOX_MEM", "512m")

# --- Search backend (used inside netbox). Keyless DuckDuckGo if unset. ---
SEARCH_BACKEND = os.environ.get("TS_SEARCH_BACKEND", "duckduckgo")  # duckduckgo|tavily|brave
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY", "")

# --- RAG ---
RAG_TOP_K = int(os.environ.get("TS_RAG_TOP_K", "5"))
RAG_COLLECTION = "toolsmith"
# Sentence-transformers embedder used by BOTH ingest (documents) and rag (queries).
# Default upgrades off the weak 384-dim all-MiniLM-L6-v2 to a stronger 384-dim
# MTEB model. Supported prefix conventions (see rag.embed_prefix): bge (query
# instruction), e5 ("query: "/"passage: "), MiniLM (none). Changing this REQUIRES
# rebuilding the chroma collection: `python -m toolsmith.ingest --reset`.
EMBED_MODEL = os.environ.get("TS_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHROMA_HOST = os.environ.get("TS_CHROMA_HOST", "")   # set -> use chroma service
CHROMA_PORT = int(os.environ.get("TS_CHROMA_PORT", "8000"))

# --- Dataset files ---
RAW_TRACES = RAW / "traces.jsonl"
QA_TRACES = RAW / "qa_traces.jsonl"          # gold-verified multi-hop QA traces (gen_qa_traces)
FILTERED_TRACES = PROCESSED / "filtered.jsonl"
TRAIN_FILE = PROCESSED / "train.jsonl"
VAL_FILE = PROCESSED / "val.jsonl"
TEST_FILE = PROCESSED / "test.jsonl"
SEEDS_FILE = CONFIGS / "seeds.jsonl"
