"""Turn the source PDF into clean, citable chunks.

The PDF is an OCR'd scan of a 1988 journal article. Its text layer has four
quirks that must be repaired before anything downstream works well:

1. Every page starts with a journal folio number and a running header.
2. Words are hyphenated across line breaks ("cult-/nural" -> "cultural").
3. Legacy SGML entities survive as literal text ("&dquo;" -> a double quote).
4. Plate pages carry OCR speckle scraped off the scanned images.

Each chunk keeps the page it came from so every answer can cite a real
location in the printed article.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Iterable

import fitz

from . import config as C

# Running headers repeated on nearly every page.
_HEADER_PATTERNS = [
    re.compile(r"^\s*tapati\s+guha\s+thakurta\s*[,.]?\s*$", re.I),
    re.compile(r"^\s*['\"]?artists,?\s+artisans\s+and\s+mass\s+picture\s+production", re.I),
    re.compile(r"^\s*notes\s+to\s+tapati\s+guha\s+thakurta\s*[,.]?\s*$", re.I),
    re.compile(r"^\s*notes\s*$", re.I),
    re.compile(r"^\s*south\s+asia\s+research", re.I),
]

# SGML entity leftovers and typographic noise.
_ENTITIES = {
    "&dquo;": '"', "&rdquo;": '"', "&ldquo;": '"',
    "&rsquo;": "'", "&lsquo;": "'", "&amp;": "&",
    "&mdash;": "-", "&ndash;": "-", "&hellip;": "...",
}

# OCR confusions that recur in this scan. Applied to the *search* text only;
# displayed quotes stay verbatim so citations remain faithful to the page.
_OCR_SEARCH_FIXES = {
    "warma": "varma",
    "idenlifiably": "identifiably",
    "shizpa": "shilpa",
    "pushpaiyazi": "pushpanjali",
    "pushpaiyali": "pushpanjali",
    "liihograph": "lithograph",
    "lihograph": "lithograph",
    "fhe": "the",
    "battala": "bat-tala",
}

_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
# A note number must start a sentence-like unit, not follow a word/"pp."/digit.
_NOTE_CANDIDATE = re.compile(r"(?:(?<=\s)|(?<=^))(\d{1,2})\.\s+(?=[A-Z\"'])")
_FIGURE = re.compile(r"Figure\s+([0-9lI]+[a-z]?)", re.I)

def _is_banner(line: str) -> bool:
    """A plate-section banner, e.g. "WOOD ENGRAVINGS OF BAT-TALA".

    Tested by case ratio rather than a strict pattern: OCR sprinkles stray
    lowercase into these all-caps rules ("LII'HOGRAPH OF fHE CALCUTTA...").
    """
    s = line.strip().strip("'\"")
    if len(s) < 10 or _FIGURE.match(s) or s.endswith((".", ",", ";")):
        return False
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) < 8:
        return False
    return sum(c.isupper() for c in alpha) / len(alpha) >= 0.75


@dataclass
class Chunk:
    cid: str
    kind: str          # "body" | "note" | "figure"
    pdf_page: int
    journal_page: int
    label: str         # human-readable citation
    group: str         # plate banner / region name
    text: str          # verbatim, for quoting
    search_text: str   # normalised, for retrieval

    def citation(self) -> str:
        return self.label


# --------------------------------------------------------------------------
# Low-level cleaning
# --------------------------------------------------------------------------
def _normalise_chars(text: str) -> str:
    for ent, rep in _ENTITIES.items():
        text = text.replace(ent, rep)
    text = unicodedata.normalize("NFKC", text)
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"')
                .replace("—", " - ").replace("–", "-"))
    return text


def _is_junk_line(line: str) -> bool:
    """True for OCR speckle scraped off a scanned plate."""
    s = line.strip()
    if not s:
        return True
    if _FIGURE.match(s):      # "Figure 2" alone on a line is a real label
        return False
    letters = sum(c.isalpha() for c in s)
    if letters < max(3, 0.45 * len(s)):
        return True
    if len(re.findall(r"[~`^|<>\\\[\]{}_]", s)) >= 3:
        return True
    words = _WORD.findall(s)
    return len(words) < 2 and len(s) < 12


def _strip_page_furniture(raw: str, is_title_page: bool = False) -> str:
    """Drop the leading folio number and any running-header lines.

    Page 1 is exempt from header stripping: there the words that become the
    running header are the article's actual title.
    """
    lines = raw.split("\n")
    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        if i < 3 and re.fullmatch(r"\d{1,3}", s):
            continue
        if not is_title_page and any(p.match(s) for p in _HEADER_PATTERNS):
            continue
        out.append(line)
    return "\n".join(out)


def _build_vocabulary(pages: list[str]) -> tuple[set[str], set[str]]:
    """Words seen away from a line-break hyphen, used to resolve wraps."""
    plain, hyphenated = set(), set()
    for text in pages:
        masked = re.sub(r"-\n", "\x00", text)   # hide wrap hyphens
        for w in _WORD.findall(masked):
            plain.add(w.lower())
        for a, b in re.findall(r"([A-Za-z]{2,})-([A-Za-z]{2,})", masked):
            hyphenated.add(a.lower() + "-" + b.lower())
    return plain, hyphenated


def _dehyphenate(text: str, plain: set[str], hyphenated: set[str]) -> str:
    """Rejoin words split across lines, keeping genuine compounds intact."""
    def repl(m: "re.Match[str]") -> str:
        a, b = m.group(1), m.group(2)
        joined = (a + b).lower()
        compound = a.lower() + "-" + b.lower()
        if joined in plain:
            return a + b
        if compound in hyphenated:
            return a + "-" + b
        return a + b          # line wraps dominate, so joining is the default
    return re.sub(r"([A-Za-z]{2,})-\n([A-Za-z]{2,})", repl, text)


def _reflow(text: str) -> str:
    """Collapse the one-clause-per-line OCR layout back into paragraphs."""
    text = re.sub(r"\n{2,}", "\x01", text)        # remember paragraph breaks
    text = text.replace("\n", " ")
    text = text.replace("\x01", "\n\n")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def make_search_text(text: str) -> str:
    """Lowercase, de-punctuate and repair known OCR confusions."""
    s = _normalise_chars(text).lower()
    s = re.sub(r"[^a-z0-9\-\s]", " ", s)
    return " ".join(_OCR_SEARCH_FIXES.get(tok, tok) for tok in s.split())


# --------------------------------------------------------------------------
# Chunk builders
# --------------------------------------------------------------------------
def _split_passage(text: str, size: int, overlap: int) -> list[str]:
    """Sentence-aware sliding window."""
    if len(text) <= size:
        return [text]
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if cur and len(cur) + len(sent) + 1 > size:
            chunks.append(cur.strip())
            if overlap:
                tail = cur[-overlap:]
                cut = tail.find(" ")
                cur = (tail[cut + 1:] if cut >= 0 else tail) + " " + sent
            else:
                cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _body_chunks(pages: dict[int, str]) -> Iterable[Chunk]:
    n = 0
    for pdf_page in range(C.BODY_PAGES[0], C.BODY_PAGES[1] + 1):
        text = pages.get(pdf_page, "")
        journal = pdf_page + C.PAGE_OFFSET
        for para in [p for p in text.split("\n\n") if len(p.strip()) >= 40]:
            for piece in _split_passage(para.strip(), C.CHUNK_CHARS, C.CHUNK_OVERLAP):
                if len(piece) < C.MIN_CHUNK_CHARS:
                    continue
                n += 1
                yield Chunk(
                    cid="B%d" % n, kind="body", pdf_page=pdf_page,
                    journal_page=journal, label="article p. %d" % journal,
                    group="Main article", text=piece,
                    search_text=make_search_text(piece),
                )


def _note_chunks(pages: dict[int, str]) -> Iterable[Chunk]:
    """Endnotes are split on their numbers so each note cites cleanly.

    Reflowing has already removed the line breaks the numbers sat on, and the
    notes are thick with decoys ("pp.4-6.", "op.cit.", "Vol.8"). So candidate
    markers are accepted only when they continue the running note sequence.
    """
    blob = ""
    page_of: list[int] = []
    for pdf_page in range(C.NOTES_PAGES[0], C.NOTES_PAGES[1] + 1):
        text = pages.get(pdf_page, "").replace("\n\n", " ")
        page_of.extend([pdf_page] * (len(text) + 1))
        blob += text + " "

    marks = []
    expected = 1
    for m in _NOTE_CANDIDATE.finditer(blob):
        if int(m.group(1)) == expected:
            marks.append(m)
            expected += 1
    if not marks:
        return

    for i, m in enumerate(marks):
        start = m.start(1)
        end = marks[i + 1].start(1) if i + 1 < len(marks) else len(blob)
        body = _reflow(blob[start:end]).strip()
        # Short notes such as "4. Ibid., 580-1." are still worth citing.
        if len(body) < 12:
            continue
        num = m.group(1)
        pdf_page = page_of[min(start, len(page_of) - 1)]
        journal = pdf_page + C.PAGE_OFFSET
        for j, piece in enumerate(_split_passage(body, C.CHUNK_CHARS, 120)):
            yield Chunk(
                cid="N" + num + (chr(97 + j) if j else ""),
                kind="note", pdf_page=pdf_page, journal_page=journal,
                label="endnote %s (p. %d)" % (num, journal), group="Endnotes",
                text=piece, search_text=make_search_text(piece),
            )


def _figure_chunks(pages: dict[int, str]) -> Iterable[Chunk]:
    banner = ""
    seq = 0
    for pdf_page in range(C.PLATE_PAGES[0], C.PLATE_PAGES[1] + 1):
        raw = pages.get(pdf_page, "")
        journal = pdf_page + C.PAGE_OFFSET
        kept = [l.strip() for l in raw.replace("\n\n", "\n").split("\n")
                if not _is_junk_line(l)]
        if not kept:
            continue
        while kept and _is_banner(kept[0]):
            banner = kept[0].strip("'\"").title()
            kept = kept[1:]
        caption = " ".join(kept).strip()
        if len(caption) < 25:
            continue
        fig = _FIGURE.search(caption)
        # OCR renders some figure numbers with a lowercase L in place of 1.
        name = fig.group(1).replace("l", "1").replace("I", "1") if fig else None
        seq += 1
        label = ("caption to Figure %s (p. %d)" % (name, journal) if name
                 else "plate caption (p. %d)" % journal)
        yield Chunk(
            cid="F%d" % seq, kind="figure", pdf_page=pdf_page,
            journal_page=journal, label=label,
            group=banner or "Plates", text=caption,
            search_text=make_search_text(banner + " " + caption),
        )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def build_corpus(pdf_path=None, verbose: bool = True) -> list[Chunk]:
    pdf_path = pdf_path or C.PDF_PATH
    doc = fitz.open(pdf_path)
    raw_pages = [p.get_text() for p in doc]

    plain, hyphenated = _build_vocabulary(raw_pages)

    # Prose wants paragraphs; plate captions need their line breaks kept so the
    # section banner can be told apart from the caption beneath it.
    flow_pages: dict[int, str] = {}
    line_pages: dict[int, str] = {}
    for i, raw in enumerate(raw_pages, start=1):
        t = _normalise_chars(raw)
        t = _strip_page_furniture(t, is_title_page=(i == 1))
        t = _dehyphenate(t, plain, hyphenated)
        line_pages[i] = t
        flow_pages[i] = _reflow(t)

    chunks = (list(_body_chunks(flow_pages)) + list(_note_chunks(flow_pages))
              + list(_figure_chunks(line_pages)))

    if verbose:
        counts = {k: sum(1 for c in chunks if c.kind == k)
                  for k in ("body", "note", "figure")}
        print("  pages parsed : %d" % len(raw_pages))
        print("  chunks built : %d  (body %d, notes %d, figures %d)"
              % (len(chunks), counts["body"], counts["note"], counts["figure"]))
    return chunks


def save_corpus(chunks: list[Chunk], path=None) -> None:
    path = path or C.CORPUS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in chunks], indent=1),
                    encoding="utf-8")


def load_corpus(path=None) -> list[Chunk]:
    path = path or C.CORPUS_FILE
    if not path.exists():
        raise FileNotFoundError(
            "No index at %s. Run:  python build_index.py" % path)
    return [Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
