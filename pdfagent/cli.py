"""Terminal chat interface.

Paste a question - with or without options - and press Enter twice.
"""
from __future__ import annotations

import sys
import time

from . import config as C
from .embed import Embedder, load_or_build
from .ingest import load_corpus, build_corpus, save_corpus
from .llm import LocalLLM
from .retriever import Retriever
from .solver import Answer, Solver, parse_question_block

# The article is full of typographic dashes and curly quotes; the default
# Windows console codepage mangles them into question marks.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# ANSI colours, disabled when output is redirected.
_TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


BOLD = lambda s: _c("1", s)
DIM = lambda s: _c("2", s)
CYAN = lambda s: _c("36", s)
GREEN = lambda s: _c("32", s)
YELLOW = lambda s: _c("33", s)
RED = lambda s: _c("31", s)

BANNER = r"""
  ___  ___  ___   _                  _
 | _ \|   \| __| /_\  __ _ ___ _ _ _| |_
 |  _/| |) | _| / _ \/ _` / -_) ' \  _|
 |_|  |___/|_| /_/ \_\__, \___|_||_\__|
                     |___/
"""

HELP = """
Commands
  /help              this message
  /sources           where the agent's knowledge comes from
  /status            model, index and timing information
  /last              show all evidence used for the last answer
  /quote <n>         print extract n from the last answer in full
  /deep on|off       trade speed for a wider evidence window
  /quit              leave

Asking
  Type a question and press Enter twice.
  For multiple choice, put each option on its own line:

      Why does the author place 'art' in quotation marks?
      A) To signal a direct quotation from a source
      B) To question whether the category applied in this context
      C) To mark a translation from Bengali
      D) To indicate an obsolete spelling
"""


def _wrap(text: str, width: int = 86, indent: str = "") -> str:
    out, line = [], indent
    for word in text.split():
        if len(line) + len(word) + 1 > width and line.strip():
            out.append(line)
            line = indent + word
        else:
            line = (line + " " + word) if line.strip() else indent + word
    if line.strip():
        out.append(line)
    return "\n".join(out)


def render(ans: Answer, elapsed: float) -> str:
    lines = []
    if ans.letter:
        head = f"  ANSWER:  {ans.letter}) {ans.text}"
        lines.append(GREEN(BOLD(head)))
        conf = {"HIGH": GREEN, "MEDIUM": YELLOW, "LOW": RED}.get(
            ans.confidence, DIM)(ans.confidence)
        extra = f" | {ans.agreement}" if ans.agreement else ""
        lines.append(DIM(f"  confidence {conf}{DIM(extra)}"))
    lines.append("")
    lines.append(BOLD("  Reasoning"))
    lines.append(_wrap(ans.reasoning, indent="    "))

    if ans.verdicts and any(v.stance for v in ans.verdicts):
        lines.append("")
        lines.append(BOLD("  Option by option"))
        for v in ans.verdicts:
            chosen = v.letter == ans.letter
            head = f"    {'->' if chosen else '  '} {v.letter}: {v.stance.lower()}"
            lines.append(GREEN(head) if chosen else head)
            if v.note:
                lines.append(DIM(_wrap(v.note[:260], indent="         ")))

    if ans.citations:
        lines.append("")
        lines.append(BOLD("  Where this comes from"))
        for label, quote in ans.citations:
            lines.append(CYAN(f"    {label}"))
            lines.append(_wrap(f'"{quote}"', indent="      "))

    lines.append("")
    lines.append(DIM(f"  [{ans.mode}, {len(ans.evidence)} extracts, {elapsed:.0f}s]"))
    return "\n".join(lines)


def read_block(prompt: str) -> str | None:
    """Read lines until a blank line. Returns None on EOF."""
    print(prompt, end="", flush=True)
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            return None
        except KeyboardInterrupt:
            print()
            return ""
        if not line.strip():
            if lines:
                break
            # Blank line before any input: keep waiting.
            continue
        lines.append(line)
        if line.strip().startswith("/"):
            break
    return "\n".join(lines)


def build_everything(rebuild: bool = False, model: str | None = None,
                     quiet: bool = False):
    if rebuild or not C.CORPUS_FILE.exists():
        print(DIM("  building index from the PDF ..."))
        chunks = build_corpus(verbose=not quiet)
        save_corpus(chunks)
    else:
        chunks = load_corpus()

    embedder = Embedder()
    embeddings = None
    if embedder.available:
        embeddings = load_or_build([c.text for c in chunks], embedder,
                                   verbose=not quiet)
    retriever = Retriever(chunks, embeddings=embeddings, embedder=embedder)
    llm = LocalLLM(model_path=model)
    return retriever, llm, Solver(retriever, llm)


def run(model: str | None = None, rebuild: bool = False,
        deep: bool = False) -> int:
    print(CYAN(BANNER))
    print("  Offline question-answering over:")
    print(BOLD("  Tapati Guha Thakurta, 'Artists, Artisans and Mass Picture "
               "Production\n  in ... Calcutta'"), DIM("(South Asia Research 8:1, 1988)"))
    print()

    retriever, llm, solver = build_everything(rebuild=rebuild, model=model)

    print(DIM(f"  index    : {len(retriever.chunks)} passages"
              f"{', semantic search on' if retriever.has_dense else ''}"))
    print(DIM(f"  model    : {llm.status()}"))
    if not llm.available:
        print(YELLOW("  Running without a language model: answers will be "
                     "passage matches only.\n  Install one with: python get_model.py"))
    if deep:
        C.MAX_EVIDENCE, C.MAX_EVIDENCE_CHARS = 14, 11000
        print(DIM("  mode     : deep (wider evidence window, slower)"))
    print(DIM("\n  Type /help for commands. Enter twice to submit.\n"))

    last: Answer | None = None
    while True:
        block = read_block(BOLD("\n> "))
        if block is None:
            print()
            return 0
        block = block.strip()
        if not block:
            continue

        low = block.lower()
        if low in ("/quit", "/exit", "/q"):
            return 0
        if low == "/help":
            print(HELP)
            continue
        if low == "/status":
            print(f"\n  model   : {llm.status()}")
            print(f"  index   : {len(retriever.chunks)} passages from "
                  f"{C.PDF_PATH.name}")
            print(f"  semantic: {'on' if retriever.has_dense else 'off'}")
            print(f"  evidence: up to {C.MAX_EVIDENCE} extracts / "
                  f"{C.MAX_EVIDENCE_CHARS} chars")
            continue
        if low == "/sources":
            kinds: dict[str, int] = {}
            for ch in retriever.chunks:
                kinds[ch.kind] = kinds.get(ch.kind, 0) + 1
            print(f"\n  {C.PDF_PATH.name}")
            print(f"    article prose  : {kinds.get('body', 0)} passages "
                  f"(pp. 3-19)")
            print(f"    endnotes       : {kinds.get('note', 0)} (pp. 20-23)")
            print(f"    plate captions : {kinds.get('figure', 0)} (pp. 24-45)")
            continue
        if low.startswith("/deep"):
            on = "on" in low
            C.MAX_EVIDENCE, C.MAX_EVIDENCE_CHARS = (
                (14, 11000) if on else (10, 7500))
            print(DIM(f"  deep mode {'on' if on else 'off'} "
                      f"({C.MAX_EVIDENCE} extracts max)"))
            continue
        if low == "/last":
            if not last:
                print(DIM("  nothing yet"))
                continue
            for i, ch in enumerate(last.evidence, 1):
                print(CYAN(f"\n  [S{i}] {ch.label}"))
                print(_wrap(ch.text, indent="     "))
            continue
        if low.startswith("/quote"):
            if not last:
                print(DIM("  nothing yet"))
                continue
            try:
                n = int(low.split()[1])
                ch = last.evidence[n - 1]
            except (IndexError, ValueError):
                print(DIM("  usage: /quote 3"))
                continue
            print(CYAN(f"\n  [S{n}] {ch.label}"))
            print(_wrap(ch.text, indent="     "))
            continue
        if block.startswith("/"):
            print(DIM("  unknown command; /help for the list"))
            continue

        question, options = parse_question_block(block)
        if llm.available:
            note = ("thinking (this model reasons at length first)"
                    if llm.is_thinking else "reading the article")
            print(DIM(f"\n  {note} ..."), flush=True)
        t0 = time.time()
        try:
            last = solver.answer(question, options)
        except KeyboardInterrupt:
            print(YELLOW("\n  cancelled"))
            continue
        print()
        print(render(last, time.time() - t0))
    return 0
