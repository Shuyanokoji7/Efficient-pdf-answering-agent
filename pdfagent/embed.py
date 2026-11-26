"""Dense semantic embeddings for the chunked article.

Keyword search finds passages that reuse the question's words. Interpretive
questions rarely do: a question about "the author's view of artisan decline"
must reach a paragraph that never says "decline". A sentence-embedding model
maps both into the same vector space, so the passage is found by meaning.

The model is BGE-base-en-v1.5 in GGUF form (~118 MB), run through the same
llama.cpp runtime as the chat model. Embeddings are computed once and cached
next to the corpus, keyed by a hash of the chunk text.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import config as C

# BGE was trained with this instruction on the query side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def find_embed_model() -> Path | None:
    env = os.environ.get("PDFAGENT_EMBED_MODEL")
    if env and Path(env).is_file():
        return Path(env)
    exact = C.MODELS_DIR / C.EMBED_MODEL["filename"]
    if exact.is_file():
        return exact
    for p in sorted(C.MODELS_DIR.glob("*.gguf")):
        if "bge" in p.name.lower() or "embed" in p.name.lower():
            return p
    return None


class Embedder:
    def __init__(self, model_path: Path | None = None, verbose: bool = False):
        self.model_path = model_path or find_embed_model()
        self.verbose = verbose
        self._llm = None

    @property
    def available(self) -> bool:
        if self.model_path is None:
            return False
        try:
            import llama_cpp  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self) -> None:
        if self._llm is not None:
            return
        from llama_cpp import Llama
        stderr_fd = None
        if not self.verbose:
            stderr_fd = os.dup(2)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
        try:
            self._llm = Llama(
                model_path=str(self.model_path),
                embedding=True,
                n_ctx=512,
                n_threads=C.N_THREADS,
                n_batch=512,
                verbose=False,
            )
        finally:
            if stderr_fd is not None:
                os.dup2(stderr_fd, 2)
                os.close(stderr_fd)

    # -- encoding ----------------------------------------------------------
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Return L2-normalised embeddings, one row per text."""
        if not self.available:
            raise RuntimeError("no embedding model available")
        self._load()
        prepared = [(QUERY_PREFIX + t if is_query else t)[:2000] for t in texts]

        rows = []
        for text in prepared:
            out = self._llm.create_embedding(text)
            vec = np.asarray(out["data"][0]["embedding"], dtype=np.float32)
            # Some builds return one vector per token; mean-pool if so.
            if vec.ndim > 1:
                vec = vec.mean(axis=0)
            rows.append(vec)

        mat = np.vstack(rows)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-9, None)


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
def _fingerprint(texts: list[str], model_name: str) -> str:
    h = hashlib.sha256(model_name.encode())
    for t in texts:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def load_or_build(texts: list[str], embedder: Embedder,
                  cache_path: Path | None = None,
                  verbose: bool = True) -> np.ndarray | None:
    """Return cached embeddings when the corpus is unchanged, else compute."""
    if not embedder.available:
        return None
    cache_path = cache_path or C.EMBED_FILE
    meta_path = cache_path.with_suffix(".meta.json")
    fp = _fingerprint(texts, embedder.model_path.name)

    if cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("fingerprint") == fp:
                return np.load(cache_path)
        except Exception:
            pass

    if verbose:
        print(f"  embedding {len(texts)} chunks with {embedder.model_path.name} ...",
              end="", flush=True)
    mat = embedder.encode(texts, is_query=False)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, mat)
    meta_path.write_text(json.dumps(
        {"fingerprint": fp, "model": embedder.model_path.name,
         "rows": int(mat.shape[0]), "dim": int(mat.shape[1])}, indent=1))
    if verbose:
        print(f" done ({mat.shape[0]}x{mat.shape[1]}).")
    return mat
