"""Central configuration: paths, retrieval sizes, model defaults.

Speed figures below were measured on the machine this was built for
(AMD Ryzen 7 5800HS, 8 cores, 16 GB RAM, no GPU):

    prompt reading   ~33 tokens/second
    answer writing   ~9.6 tokens/second   (4B model, Q4_K_M)

Reading the evidence is therefore the dominant cost, which is why the
retrieval budget below is tuned in tokens rather than chunk counts.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_pdf(root: Path = ROOT) -> Path:
    """The PDF to answer questions about.

    PDFAGENT_PDF wins if it is set; otherwise the first *.pdf sitting in the
    project root, alphabetically, so a run is reproducible when several are
    present. With no PDF at all the returned path simply does not exist, and
    callers report that to the user.
    """
    override = os.environ.get("PDFAGENT_PDF")
    if override:
        return Path(override).expanduser().resolve()
    found = sorted(root.glob("*.pdf"), key=lambda p: p.name.lower())
    return found[0] if found else root / "document.pdf"


PDF_PATH = find_pdf()
INDEX_DIR = ROOT / "index"
MODELS_DIR = ROOT / "models"
CORPUS_FILE = INDEX_DIR / "corpus.json"
EMBED_FILE = INDEX_DIR / "embeddings.npy"

# --- Document layout (discovered by inspecting this PDF) -------------------
# PDF page 1 carries journal page 3, so journal page = pdf page + offset.
PAGE_OFFSET = 2
BODY_PAGES = (1, 17)      # PDF pages holding the article prose
NOTES_PAGES = (18, 21)    # PDF pages holding the numbered endnotes
PLATE_PAGES = (22, 43)    # PDF pages holding figure plates + captions

# --- Chunking --------------------------------------------------------------
CHUNK_CHARS = 900
CHUNK_OVERLAP = 220
MIN_CHUNK_CHARS = 120

# --- Retrieval -------------------------------------------------------------
TOP_K_QUESTION = 8        # chunks retrieved for the bare question
TOP_K_PER_OPTION = 3      # chunks retrieved for question + each option
MAX_EVIDENCE = 10         # hard cap on chunks shown to the model
MAX_EVIDENCE_CHARS = 7500

# Interpretive questions need argument flow, not isolated sentences, so the
# chunks on either side of a strong hit are pulled in with it.
NEIGHBOUR_EXPANSION = 1

# Fusion weights for the three retrieval signals.
W_WORD = 0.40             # BM25 over stemmed words
W_CHAR = 0.18             # character n-grams, robust to OCR damage
W_DENSE = 0.42            # sentence embeddings, robust to paraphrase

# --- Local LLM -------------------------------------------------------------
N_CTX = int(os.environ.get("PDFAGENT_CTX", 8192))
N_THREADS = int(os.environ.get("PDFAGENT_THREADS", 8))
MAX_TOKENS = int(os.environ.get("PDFAGENT_MAX_TOKENS", 700))
TEMPERATURE = float(os.environ.get("PDFAGENT_TEMP", 0.15))
# Thinking models need far more room before they reach their final answer.
MAX_TOKENS_THINKING = int(os.environ.get("PDFAGENT_MAX_TOKENS_THINKING", 3200))

EMBED_MODEL = dict(
    repo="CompendiumLabs/bge-base-en-v1.5-gguf",
    filename="bge-base-en-v1.5-q8_0.gguf",
    gb=0.118,
    note="Semantic search. Small, fast, and a large quality win.",
)

MODEL_TIERS = {
    "fast": dict(
        repo="bartowski/Qwen2.5-3B-Instruct-GGUF",
        filename="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        gb=1.93,
        speed="~70 s / question",
        note="Lightest. Fine for factual recall, weakest at interpretation.",
    ),
    "balanced": dict(
        repo="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        gb=2.50,
        speed="~100 s / question",
        note="Default. A 2025 model that reasons better than older 7B ones.",
    ),
    "thinking": dict(
        repo="unsloth/Qwen3-4B-Thinking-2507-GGUF",
        filename="Qwen3-4B-Thinking-2507-Q4_K_M.gguf",
        gb=2.50,
        speed="~4 min / question",
        note="Reasons step by step before answering. Best for inference "
             "questions about implied meaning. Slow but the deepest reader.",
    ),
    "large": dict(
        repo="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        gb=4.68,
        speed="~3.5 min / question",
        note="More world knowledge. Close other apps before using.",
    ),
}
DEFAULT_TIER = "balanced"

# Filenames that mean the model emits a <think> block before its answer.
THINKING_HINTS = ("thinking", "-think", "r1-", "deepseek-r1", "qwq")


def is_thinking_model(filename: str) -> bool:
    low = filename.lower()
    return any(h in low for h in THINKING_HINTS)
