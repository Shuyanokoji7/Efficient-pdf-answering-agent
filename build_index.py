"""Rebuild the search index from the PDF.

    python build_index.py

Run this after replacing the PDF or changing the chunking settings. The agent
builds the index automatically on first run, so this is only needed to force a
refresh.
"""
from __future__ import annotations

from pdfagent import config as C
from pdfagent.embed import Embedder, load_or_build
from pdfagent.ingest import build_corpus, save_corpus


def main() -> int:
    if not C.PDF_PATH.exists():
        print(f"No PDF found in {C.ROOT}")
        print("  put the article there (any filename), or set PDFAGENT_PDF")
        return 1

    print(f"Reading {C.PDF_PATH.name}")
    chunks = build_corpus()
    save_corpus(chunks)
    print(f"  saved {C.CORPUS_FILE}")

    embedder = Embedder()
    if embedder.available:
        load_or_build([c.text for c in chunks], embedder)
        print(f"  saved {C.EMBED_FILE}")
    else:
        print("  no embedding model found - semantic search disabled.")
        print("  add it with:  python get_model.py --embed")

    pages = sorted({c.journal_page for c in chunks})
    print(f"\nIndexed journal pages {pages[0]}-{pages[-1]} "
          f"into {len(chunks)} passages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
