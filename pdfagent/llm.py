"""Thin wrapper around a local GGUF model run on the CPU via llama.cpp.

The agent is designed to degrade gracefully: if no model file is present (or
llama-cpp-python is missing) everything still runs on the evidence-scoring
reasoner in solver.py. The LLM upgrades the quality of the explanation; it is
not load-bearing for the citations, which always come from the retriever.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from . import config as C

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"^.*?</think>", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Remove a reasoning model's scratchpad, keeping only its final answer."""
    original = text
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text.lower():
        text = _THINK_OPEN.sub("", text, count=1)
    if "<think>" in text.lower():
        text = re.split(r"<think>", text, maxsplit=1, flags=re.I)[0]
    text = text.strip()
    # A run that hit the token ceiling mid-thought has no answer after the
    # scratchpad. Hand back the reasoning itself rather than nothing - it
    # usually still contains a usable conclusion.
    if not text and original.strip():
        return re.sub(r"</?think>", "", original, flags=re.I).strip()
    return text


def find_model(preferred: str | None = None) -> Path | None:
    """Locate a GGUF file: an explicit path, then the configured tier, then any."""
    if preferred:
        p = Path(preferred)
        if p.is_file():
            return p
        p = C.MODELS_DIR / preferred
        if p.is_file():
            return p
    env = os.environ.get("PDFAGENT_MODEL")
    if env and Path(env).is_file():
        return Path(env)

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tier = C.MODEL_TIERS[C.DEFAULT_TIER]
    exact = C.MODELS_DIR / tier["filename"]
    if exact.is_file():
        return exact
    found = sorted(C.MODELS_DIR.glob("*.gguf"), key=lambda p: -p.stat().st_size)
    return found[0] if found else None


class LocalLLM:
    """Loads lazily so starting the chat is instant even with a big model."""

    def __init__(self, model_path: str | None = None, n_ctx: int | None = None,
                 n_threads: int | None = None, verbose: bool = False):
        self.model_path = find_model(model_path)
        self.n_ctx = n_ctx or C.N_CTX
        self.n_threads = n_threads or C.N_THREADS
        self.verbose = verbose
        self._llm = None
        self._error: str | None = None
        self.is_thinking = bool(
            self.model_path and C.is_thinking_model(self.model_path.name))

    # -- availability ------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.model_path is not None and self._import_ok()

    def _import_ok(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
            return True
        except Exception as exc:                      # pragma: no cover
            self._error = f"llama-cpp-python not importable: {exc}"
            return False

    def status(self) -> str:
        if self.model_path is None:
            return ("no local model found - running on the evidence reasoner.\n"
                    "   Add one with:  python get_model.py")
        if not self._import_ok():
            return f"model found but {self._error}"
        size = self.model_path.stat().st_size / 1e9
        loaded = "loaded" if self._llm is not None else "not yet loaded"
        return f"{self.model_path.name} ({size:.2f} GB, ctx {self.n_ctx}, {loaded})"

    # -- loading -----------------------------------------------------------
    def load(self) -> None:
        if self._llm is not None or not self.available:
            return
        from llama_cpp import Llama
        print(f"  loading {self.model_path.name} ... ", end="", flush=True)
        # llama.cpp chatters on stderr during load; keep the console clean.
        stderr_fd = None
        if not self.verbose:
            stderr_fd = os.dup(2)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
        try:
            self._llm = Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_batch=512,
                use_mlock=False,
                verbose=False,
            )
        finally:
            if stderr_fd is not None:
                os.dup2(stderr_fd, 2)
                os.close(stderr_fd)
        print("ready.")

    # -- generation --------------------------------------------------------
    def chat(self, system: str, user: str, max_tokens: int | None = None,
             temperature: float | None = None, stream: bool = False) -> str:
        if not self.available:
            raise RuntimeError("no local model available")
        self.load()
        if max_tokens is None:
            max_tokens = (C.MAX_TOKENS_THINKING if self.is_thinking
                          else C.MAX_TOKENS)
        kwargs = dict(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=C.TEMPERATURE if temperature is None else temperature,
            top_p=0.9,
            repeat_penalty=1.05,
        )
        # A thinking model's scratchpad is long and not meant for the reader,
        # so stream only the answer that follows it.
        if not stream or self.is_thinking:
            out = self._llm.create_chat_completion(**kwargs)
            return strip_thinking(out["choices"][0]["message"]["content"])

        parts: list[str] = []
        for piece in self._llm.create_chat_completion(stream=True, **kwargs):
            delta = piece["choices"][0].get("delta", {}).get("content")
            if delta:
                parts.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
        sys.stdout.write("\n")
        return strip_thinking("".join(parts))
