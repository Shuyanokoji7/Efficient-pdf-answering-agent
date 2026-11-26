"""Local browser interface for the offline Q&A agent.

    python web.py                 open the UI at http://127.0.0.1:7860
    python web.py --port 8000     use a different port
    python web.py --no-browser    don't auto-open a tab

Runs entirely offline. Telemetry, the launch version-check and the theme's
webfont fetch are all disabled below, and share=False means no tunnel is
ever created. The only step that needed the internet was installing gradio.
"""
from __future__ import annotations

import os

# Must be set before gradio is imported: these are read at import time.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import html as _html
import threading
import time
from pathlib import Path

import gradio as gr

from pdfagent import config as C
from pdfagent.cli import build_everything
from pdfagent.solver import Answer, parse_question_block

# Loaded models, keyed by tier. Keeping them here means switching tiers and
# switching back does not pay the load cost twice.
_SOLVERS: dict[str, object] = {}
_STOP = threading.Event()

REPORT_PATH = C.ROOT / "report.md"


# --------------------------------------------------------------------------
# Model handling
# --------------------------------------------------------------------------
def installed_tiers() -> list[str]:
    return [name for name, spec in C.MODEL_TIERS.items()
            if (C.MODELS_DIR / spec["filename"]).exists()]


def get_solver(tier: str):
    if tier not in _SOLVERS:
        path = str(C.MODELS_DIR / C.MODEL_TIERS[tier]["filename"])
        _SOLVERS[tier] = build_everything(model=path, quiet=True)[2]
    return _SOLVERS[tier]


def split_blocks(text: str) -> list[str]:
    return [b.strip() for b in text.split("\n\n") if b.strip()]


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
E = _html.escape

STANCE_MARK = {"SUPPORTED": "stated", "CONTRADICTED": "contradicted",
               "NOT STATED": "not supported", "UNCLEAR": "unclear"}


def card(n: int, ans: Answer, elapsed: float) -> str:
    conf = (ans.confidence or "").upper()
    badge = f'<span class="badge {conf.lower()}">{E(conf)}</span>' if conf else ""
    agree = f'<span class="meta">{E(ans.agreement)}</span>' if ans.agreement else ""

    if ans.letter:
        head = (f'<div class="ans">&#10003; {E(ans.letter)}) {E(ans.text)}'
                f' {badge} {agree}</div>')
    else:
        head = '<div class="ans none">no single option selected</div>'

    parts = [f'<div class="card"><div class="qline">'
             f'<span class="num">{n}</span>{E(ans.question)}</div>', head]

    if ans.reasoning:
        parts.append('<details open><summary>reasoning</summary>'
                     f'<p>{E(ans.reasoning)}</p></details>')

    if ans.verdicts and any(v.stance for v in ans.verdicts):
        rows = []
        for v in ans.verdicts:
            pick = " pick" if v.letter == ans.letter else ""
            stance = STANCE_MARK.get((v.stance or "").upper(),
                                     (v.stance or "").lower())
            rows.append(
                f'<div class="opt{pick}"><b>{E(v.letter)}</b>'
                f'<span class="stance">{E(stance)}</span>'
                f'<span class="otext">{E(v.text)}</span>'
                + (f'<div class="note">{E(v.note)}</div>' if v.note else "")
                + '</div>')
        parts.append('<details><summary>option by option</summary>'
                     + "".join(rows) + '</details>')

    if ans.citations:
        cites = "".join(
            f'<div class="cite"><div class="label">{E(label)}</div>'
            f'<blockquote>{E(quote)}</blockquote></div>'
            for label, quote in ans.citations)
        parts.append(f'<details><summary>evidence &middot; '
                     f'{len(ans.citations)} citations</summary>{cites}</details>')

    parts.append(f'<div class="foot">{E(ans.mode)} &middot; '
                 f'{len(ans.evidence)} extracts &middot; {elapsed:.0f}s</div></div>')
    return "".join(parts)


def to_markdown(rows: list[tuple[int, Answer, float]]) -> str:
    out = ["# Passage report", "",
           f"{len(rows)} questions - {C.PDF_PATH.name}", ""]
    for n, ans, el in rows:
        out.append(f"## {n}. {ans.question}")
        for letter, opt in ans.options.items():
            out.append(f"- {letter}) {opt}")
        out.append("")
        if ans.letter:
            out.append(f"**Answer: {ans.letter}) {ans.text}** ({ans.confidence})")
        out.append("")
        out.append(ans.reasoning)
        out.append("")
        for label, quote in ans.citations:
            out.append(f"> {quote}  ")
            out.append(f"> -- {label}")
            out.append("")
        out.append(f"_{ans.mode}, {len(ans.evidence)} extracts, {el:.0f}s_")
        out.append("")
        out.append("---")
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# The run loop (a generator, so the page fills in as answers arrive)
# --------------------------------------------------------------------------
def run_batch(text: str, tier: str, deep: bool):
    _STOP.clear()
    blocks = split_blocks(text or "")
    if not blocks:
        yield ("Paste some questions first, or upload a .txt file.",
               "", gr.update(visible=False))
        return
    if not tier:
        yield ("No model installed. Run `python get_model.py` first.",
               "", gr.update(visible=False))
        return

    C.MAX_EVIDENCE, C.MAX_EVIDENCE_CHARS = (14, 11000) if deep else (10, 7500)

    total = len(blocks)
    warm = tier in _SOLVERS
    yield ((f"Using **{tier}** (already loaded)." if warm
            else f"Loading **{tier}** ... first run takes a moment."),
           "", gr.update(visible=False))

    t_start = time.time()
    solver = get_solver(tier)

    cards: list[str] = []
    rows: list[tuple[int, Answer, float]] = []

    for i, block in enumerate(blocks, 1):
        if _STOP.is_set():
            break

        done = i - 1
        per = (time.time() - t_start) / done if done else 0
        eta = f" - about {per * (total - done) / 60:.0f} min left" if done else ""
        yield (f"**{i} / {total}** - reading the article{eta}",
               "".join(cards), gr.update(visible=False))

        question, options = parse_question_block(block)
        t0 = time.time()
        try:
            ans = solver.answer(question, options)
        except Exception as exc:
            cards.append(f'<div class="card err">Question {i} failed: '
                         f'{E(str(exc))}</div>')
            continue
        el = time.time() - t0
        rows.append((i, ans, el))
        cards.append(card(i, ans, el))
        yield (f"**{i} / {total}** done", "".join(cards),
               gr.update(visible=False))

    if rows:
        REPORT_PATH.write_text(to_markdown(rows), encoding="utf-8")
    mins = (time.time() - t_start) / 60
    high = sum(1 for _, a, _ in rows if (a.confidence or "").upper() == "HIGH")
    head = ("Stopped" if _STOP.is_set() else "Finished")
    yield (f"{head} **{len(rows)} / {total}** in {mins:.1f} min "
           f"- {high} high confidence",
           "".join(cards),
           gr.update(visible=bool(rows),
                     value=str(REPORT_PATH) if rows else None))


def stop():
    _STOP.set()
    return "Stopping after the current question ..."


def load_file(f):
    if not f:
        return gr.update()
    return Path(f).read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 1000px !important; }
#out { display: flex; flex-direction: column; gap: 14px; }
.card { border: 1px solid var(--border-color-primary); border-radius: 10px;
        padding: 14px 16px; background: var(--background-fill-secondary); }
.card.err { border-color: #c0392b; }
.qline { font-weight: 600; margin-bottom: 10px; line-height: 1.45; }
.num { display: inline-block; min-width: 1.6em; opacity: .5; }
.ans { font-size: 1.05em; font-weight: 650; margin-bottom: 10px;
       color: #15803d; }
.ans.none { color: var(--body-text-color-subdued); font-weight: 500; }
.badge { font-size: .7em; font-weight: 700; letter-spacing: .06em;
         padding: 2px 7px; border-radius: 999px; vertical-align: 2px;
         margin-left: 6px; }
.badge.high { background: #15803d; color: #fff; }
.badge.medium { background: #b45309; color: #fff; }
.badge.low { background: #b91c1c; color: #fff; }
.meta { font-size: .78em; font-weight: 400; opacity: .6; margin-left: 6px;
        color: var(--body-text-color); }
details { margin-top: 6px; }
summary { cursor: pointer; font-size: .85em; text-transform: uppercase;
          letter-spacing: .05em; opacity: .65; padding: 3px 0; }
details p { margin: 6px 0 2px; line-height: 1.6; }
.opt { padding: 6px 0 6px 10px; border-left: 2px solid transparent; }
.opt.pick { border-left-color: #15803d; background: rgba(21,128,61,.06); }
.opt b { margin-right: 8px; }
.stance { font-size: .72em; text-transform: uppercase; letter-spacing: .05em;
          opacity: .6; margin-right: 8px; }
.otext { font-size: .92em; }
.note { font-size: .85em; opacity: .7; margin: 3px 0 0 18px; line-height: 1.5; }
.cite { margin: 8px 0; }
.cite .label { font-size: .78em; opacity: .6; }
.cite blockquote { margin: 3px 0 0; padding-left: 10px;
                   border-left: 2px solid var(--border-color-primary);
                   font-style: italic; line-height: 1.55; }
.foot { margin-top: 10px; font-size: .75em; opacity: .5; }
"""

# Plain strings, not gr.themes.GoogleFont: nothing is fetched at render time.
THEME = gr.themes.Soft(
    font=["system-ui", "Segoe UI", "Helvetica", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
)

PLACEHOLDER = """Which South Indian artist's mythological paintings were mass-reproduced as oleographs?
A) Bamapada Banerjee
B) Raja Ravi Varma
C) Nrityalal Datta
D) Girindranath Datta

What chiefly caused the decline of the Bat-tala wood-engraving trade by the 1880s?
A) Government censorship of popular prints
B) The migration of engravers out of Calcutta
C) Competition from lithographs and oleographs of religious pictures
D) A collapse in demand for religious imagery"""


def build_ui() -> gr.Blocks:
    tiers = installed_tiers()
    default = C.DEFAULT_TIER if C.DEFAULT_TIER in tiers else (
        tiers[0] if tiers else None)

    # Gradio 6 moved theme/css from the Blocks constructor to launch().
    with gr.Blocks(title="Passage", analytics_enabled=False) as demo:
        gr.Markdown(
            "## Passage\n"
            "Offline Q&A over Tapati Guha Thakurta, *'Artists, Artisans and "
            "Mass Picture Production in ... Calcutta'* "
            "(South Asia Research 8:1, 1988)")

        with gr.Row():
            tier = gr.Dropdown(tiers, value=default, label="Model",
                               scale=2, interactive=True)
            deep = gr.Checkbox(False, label="Deep (14 extracts, slower)",
                               scale=2)
            run_btn = gr.Button("Run", variant="primary", scale=1)
            stop_btn = gr.Button("Stop", scale=1)

        with gr.Row():
            upload = gr.File(label="Upload a .txt", file_types=[".txt"],
                             height=120, scale=1)
            box = gr.Textbox(label="Questions  (blank line between each)",
                             placeholder=PLACEHOLDER, lines=12, scale=3)

        status = gr.Markdown("")
        out = gr.HTML(elem_id="out")
        dl = gr.File(label="report.md", visible=False, interactive=False)

        upload.upload(load_file, upload, box)
        ev = run_btn.click(run_batch, [box, tier, deep], [status, out, dl])
        stop_btn.click(stop, None, status, cancels=[ev])

    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not C.PDF_PATH.exists():
        print(f"No PDF found in {C.ROOT}")
        print("  put the article there (any filename), or set PDFAGENT_PDF")
        return 1
    if not installed_tiers():
        print("No model installed. Run:  python get_model.py")
        return 1

    build_ui().launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
        theme=THEME,
        css=CSS,
        share=False,          # never opens a tunnel
        ssr_mode=False,       # no node-side rendering
        pwa=False,
        enable_monitoring=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
