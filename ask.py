"""Offline Q&A agent for the Guha Thakurta print-iconography article.

    python ask.py                       interactive chat
    python ask.py --deep                wider evidence window, slower
    python ask.py -q "question"         answer one question and exit
    python ask.py -f questions.txt      batch mode (blank line between items)
    python ask.py --rebuild             re-read the PDF and rebuild the index
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pdfagent import config as C
from pdfagent.cli import build_everything, render, run
from pdfagent.solver import parse_question_block


def answer_one(solver, text: str) -> None:
    question, options = parse_question_block(text)
    t0 = time.time()
    ans = solver.answer(question, options)
    print(f"\nQ: {question}")
    for letter, opt in options.items():
        print(f"   {letter}) {opt}")
    print(render(ans, time.time() - t0))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--question", help="answer one question and exit")
    ap.add_argument("-f", "--file", help="file of questions, blank-line separated")
    ap.add_argument("-m", "--model", help="path to a .gguf model to use")
    ap.add_argument("-t", "--tier", choices=list(C.MODEL_TIERS),
                    help="use an installed tier by name, e.g. --tier thinking")
    ap.add_argument("--deep", action="store_true",
                    help="wider evidence window for interpretive questions")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-read the PDF and rebuild the index")
    args = ap.parse_args()

    if not C.PDF_PATH.exists():
        print(f"No PDF found in {C.ROOT}", file=sys.stderr)
        print("  put the article there (any filename), or set PDFAGENT_PDF",
              file=sys.stderr)
        return 1

    if args.tier and not args.model:
        wanted = C.MODELS_DIR / C.MODEL_TIERS[args.tier]["filename"]
        if not wanted.exists():
            print(f"Tier '{args.tier}' is not installed.\n"
                  f"  get it with:  python get_model.py --tier {args.tier}",
                  file=sys.stderr)
            return 1
        args.model = str(wanted)

    if args.deep:
        C.MAX_EVIDENCE, C.MAX_EVIDENCE_CHARS = 14, 11000

    if args.question or args.file:
        _, _, solver = build_everything(rebuild=args.rebuild, model=args.model)
        if args.question:
            answer_one(solver, args.question)
        else:
            blocks = [b.strip() for b in
                      Path(args.file).read_text(encoding="utf-8").split("\n\n")
                      if b.strip()]
            for i, block in enumerate(blocks, 1):
                print(f"\n{'=' * 78}\n[{i}/{len(blocks)}]")
                answer_one(solver, block)
        return 0

    return run(model=args.model, rebuild=args.rebuild, deep=args.deep)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
