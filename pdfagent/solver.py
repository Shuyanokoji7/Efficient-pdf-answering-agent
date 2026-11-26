"""Question answering and multiple-choice reasoning over the retrieved evidence.

Two reasoning paths share one retrieval front-end:

* **LLM path** - the local model reads the extracts and judges each option in
  turn, citing the extract it relied on.
* **Evidence path** - a scorer that weighs how strongly each option's content
  words are supported by the retrieved passages. It runs when no model is
  installed, and it also acts as a cross-check on the model's pick.

Citations never come from the model. They are taken from the retriever's own
records, so a quoted sentence always exists on the page it claims.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import config as C
from .ingest import Chunk
from .retriever import Retriever, tokenize

_OPTION_LINE = re.compile(
    r"^\s*[\(\[]?([A-Ha-h]|\d{1,2})[\)\].:\-]\s+(.{1,400})$")
_NEGATIVE_Q = re.compile(
    r"\b(not|never|except|incorrect|false|untrue|least)\b", re.I)


@dataclass
class OptionVerdict:
    letter: str
    text: str
    stance: str = "UNCLEAR"      # SUPPORTED / CONTRADICTED / NOT STATED
    note: str = ""
    score: float = 0.0


@dataclass
class Answer:
    question: str
    options: dict[str, str]
    letter: str | None
    text: str
    confidence: str
    reasoning: str
    verdicts: list[OptionVerdict] = field(default_factory=list)
    citations: list[tuple[str, str]] = field(default_factory=list)  # (label, quote)
    evidence: list[Chunk] = field(default_factory=list)
    mode: str = "evidence"
    agreement: str | None = None


# --------------------------------------------------------------------------
# Input parsing
# --------------------------------------------------------------------------
def parse_question_block(block: str) -> tuple[str, dict[str, str]]:
    """Split a pasted MCQ into its stem and its options.

    Accepts "A) x", "A. x", "(A) x", "1) x" and similar. Lines before the
    first option line make up the question.
    """
    lines = [l.rstrip() for l in block.strip().splitlines() if l.strip()]
    stem: list[str] = []
    options: dict[str, str] = {}
    seen_option = False

    for line in lines:
        m = _OPTION_LINE.match(line)
        # Guard against a question that merely starts with "A " - require that
        # options arrive in order and that there are at least two of them.
        if m:
            # Keep the user's own labelling: an answer of "3" should come back
            # as "3", not silently renumbered to "C".
            key = m.group(1).upper()
            if not seen_option or key not in options:
                options[key] = m.group(2).strip()
                seen_option = True
                continue
        if seen_option and options:
            # Continuation of the previous option (wrapped line).
            last = list(options)[-1]
            options[last] = (options[last] + " " + line.strip()).strip()
        else:
            stem.append(line.strip())

    if len(options) < 2:
        return block.strip(), {}

    # A numbered question stem ("12. Why does the author...") looks exactly
    # like an option. If lettered options are also present, the digit-keyed
    # entry is the question number, so fold it back into the stem.
    lettered = [k for k in options if k.isalpha()]
    numbered = [k for k in options if k.isdigit()]
    if lettered and numbered and len(lettered) >= 2:
        for k in numbered:
            stem.append(options.pop(k))

    return " ".join(stem).strip(), options


# --------------------------------------------------------------------------
# Evidence-only scorer
# --------------------------------------------------------------------------
class EvidenceScorer:
    """Rates each option by how well the article's own words back it up."""

    def __init__(self, retriever: Retriever):
        self.ret = retriever

    def _idf(self, term: str) -> float:
        # Unseen terms are probably rare names, so treat them as informative.
        return self.ret.idf.get(term, 3.2)

    def score_option(self, question: str, option: str,
                     evidence: list[Chunk]) -> tuple[float, Chunk | None]:
        """How strongly does one passage back this option *for this question*?

        The two coverage terms are multiplied rather than added. An option only
        scores when a single passage contains both the option's own wording and
        the question's distinctive terms; a passage that merely mentions the
        name somewhere else in the article should not win.
        """
        o_set = set(tokenize(option))
        if not o_set:
            return 0.0, None
        q_set = set(tokenize(question)) - o_set
        total_o = sum(self._idf(t) for t in o_set) or 1.0
        total_q = sum(self._idf(t) for t in q_set) or 1.0

        char_sims = self.ret.char_similarity(option, evidence)

        best, best_chunk = 0.0, None
        per_chunk = []
        for ch, csim in zip(evidence, char_sims):
            c_terms = set(tokenize(ch.search_text))
            o_cov = sum(self._idf(t) for t in o_set & c_terms) / total_o
            q_cov = sum(self._idf(t) for t in q_set & c_terms) / total_q
            # Character similarity rescues paraphrases that share word stems.
            lexical = 0.72 * o_cov + 0.28 * min(1.0, csim / 0.35)
            s = lexical * (0.30 + 0.70 * q_cov)
            per_chunk.append(s)
            if s > best:
                best, best_chunk = s, ch

        per_chunk.sort(reverse=True)
        spread = sum(per_chunk[:3]) / 3 if per_chunk else 0.0
        # Long options are not automatically better supported.
        length_norm = 1 / (1 + 0.05 * math.sqrt(max(0, len(o_set) - 5)))
        return (0.78 * best + 0.22 * spread) * length_norm, best_chunk

    def rank(self, question: str, options: dict[str, str],
             evidence: list[Chunk]) -> list[OptionVerdict]:
        verdicts = []
        for letter, text in options.items():
            s, chunk = self.score_option(question, text, evidence)
            v = OptionVerdict(letter=letter, text=text, score=s)
            v.note = f"best match: {chunk.label}" if chunk else "no matching passage"
            verdicts.append(v)

        top = max((v.score for v in verdicts), default=0.0)
        for v in verdicts:
            if top <= 0:
                v.stance = "NOT STATED"
            elif v.score >= 0.75 * top and v.score > 0.12:
                v.stance = "SUPPORTED"
            elif v.score < 0.35 * top:
                v.stance = "NOT STATED"
            else:
                v.stance = "WEAKLY SUPPORTED"
        return verdicts


# --------------------------------------------------------------------------
# Prompting
# --------------------------------------------------------------------------
_SYSTEM = (
    "You are a literary and historical analyst working on one scholarly "
    "article: Tapati Guha Thakurta, 'Artists, Artisans and Mass Picture "
    "Production in Late Nineteenth- and Early Twentieth-Century Calcutta: "
    "the Changing Iconography of Popular Prints', South Asia Research 8(1), "
    "1988.\n\n"
    "Most questions you receive cannot be answered by matching words. They "
    "ask what the author ARGUES, IMPLIES, or TAKES FOR GRANTED. So read for "
    "the argument, not the vocabulary:\n"
    "- What claim is the author advancing, and against what alternative?\n"
    "- What does her choice of words reveal about her attitude (irony, "
    "scare quotes, 'so-called', hedging)?\n"
    "- What follows logically from what she states, even if left unsaid?\n\n"
    "Rules:\n"
    "1. Ground every judgement in the supplied extracts. Reasoned inference "
    "FROM the extracts is expected; outside knowledge is not.\n"
    "2. An option can be correct because it is implied, not only when it is "
    "stated word for word. Equally, an option that merely repeats the "
    "article's vocabulary may still be wrong.\n"
    "3. Test every option before choosing. Prefer the option that fits the "
    "author's whole argument over one that matches an isolated phrase.\n"
    "4. Cite the extract number, like [S2], for each judgement.\n"
    "5. If the extracts do not settle it, choose the best-supported option "
    "and mark confidence LOW. Never refuse to answer.\n"
    "6. Follow the output format exactly."
)

_MCQ_FORMAT = (
    "Answer in EXACTLY this format and nothing else:\n\n"
    "EVIDENCE: <2-3 sentences: what the extracts establish, and what the "
    "author's underlying point is>\n"
    "{option_lines}"
    "ANSWER: <single letter>\n"
    "CONFIDENCE: <HIGH or MEDIUM or LOW>\n"
    "WHY: <one sentence: the reasoning that decided it, naming the extract>"
)

_STANCES = "STATED|IMPLIED|CONTRADICTED|NOT SUPPORTED"


def _format_evidence(evidence: list[Chunk]) -> str:
    out = []
    for i, ch in enumerate(evidence, start=1):
        out.append(f"[S{i}] ({ch.label}) {ch.text}")
    return "\n\n".join(out)


def build_mcq_prompt(question: str, options: dict[str, str],
                     evidence: list[Chunk]) -> str:
    option_lines = "".join(
        f"{L}: <{_STANCES}> - <max 20 words on why> [S#]\n"
        for L in options
    )
    opts = "\n".join(f"{L}) {t}" for L, t in options.items())
    hint = ""
    if _NEGATIVE_Q.search(question):
        hint = ("\nNOTE: this question asks which option is NOT true / is the "
                "exception. The correct answer is the option the extracts "
                "contradict or leave unsupported, while the others hold.\n")
    return (
        f"EXTRACTS\n{_format_evidence(evidence)}\n\n"
        f"QUESTION\n{question}\n\n"
        f"OPTIONS\n{opts}\n{hint}\n"
        + _MCQ_FORMAT.format(option_lines=option_lines)
    )


def build_open_prompt(question: str, evidence: list[Chunk]) -> str:
    return (
        f"EXTRACTS\n{_format_evidence(evidence)}\n\n"
        f"QUESTION\n{question}\n\n"
        "Answer in 3-7 sentences using the extracts. Explain the author's "
        "reasoning, not just her wording, and say which parts are her "
        "explicit claims and which are implications. Cite [S#] after each "
        "claim. If the extracts do not cover it, say so plainly."
    )


# --------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------
def _salvage_reasoning(raw: str, answer: str | None,
                       stances: dict[str, tuple[str, str]]) -> str:
    """Build a readable justification when the formatted block never arrived.

    Reasoning models that run out of tokens mid-draft leave a long scratchpad
    with no final section. Their per-option judgements are usually sound, so
    those are reported instead of dumping the raw stream of thought.
    """
    if answer and answer in stances:
        stance, note = stances[answer]
        if note:
            return f"{answer} is {stance.lower()}: {note}"
    # Fall back to the last few complete sentences of the stream.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    tail = " ".join(sentences[-3:])
    return tail[:600] if tail else "(the model did not produce a usable explanation)"


def parse_llm_answer(raw: str, options: dict[str, str]) -> tuple[str | None, str, dict[str, tuple[str, str]], str]:
    # Alternation rather than a character class: an option key may be "10".
    keys = "|".join(re.escape(k) for k in
                    sorted(options, key=len, reverse=True))

    def last(pattern: str, flags=re.I | re.M):
        """A reasoning model drafts its answer several times before settling.

        Taking the final match keeps the version it actually committed to,
        rather than an abandoned first attempt.
        """
        found = list(re.finditer(pattern, raw, flags))
        return found[-1] if found else None

    answer = None
    m = last(rf"ANSWER\s*[:\-]\s*\(?({keys})\)?\s*(?:[).:\-]|$|\s)")
    if m:
        answer = m.group(1).upper()

    conf_m = last(r"CONFIDENCE\s*[:\-]\s*(HIGH|MEDIUM|LOW)")
    confidence = conf_m.group(1).upper() if conf_m else "MEDIUM"

    stances: dict[str, tuple[str, str]] = {}
    for L in options:
        sm = last(
            rf"^[^\S\n]*\**\(?{re.escape(L)}\)?\**[^\S\n]*[:\-][^\S\n]*\**"
            rf"({_STANCES}|SUPPORTED|NOT STATED)\**[^\S\n]*[-–:]?[^\S\n]*(.*)$")
        if sm:
            stances[L] = (sm.group(1).upper(), sm.group(2).strip())

    ev = last(r"EVIDENCE\s*[:\-]\s*(.+?)(?=\n[^\S\n]*\(?[A-H0-9]\)?\s*[:\-]|"
              r"\n[^\S\n]*ANSWER|\Z)", re.S | re.I)
    why = last(r"WHY\s*[:\-]\s*(.+?)(?=\n[^\S\n]*[A-Z]{3,}\s*[:\-]|\Z)",
               re.S | re.I)
    parts = []
    for match in (ev, why):
        if not match:
            continue
        text = " ".join(match.group(1).split())
        # A runaway capture means the structure was never found and we have
        # swept up the model's scratchpad; drop it rather than show it.
        if text and len(text) < 1400:
            parts.append(text)
    reasoning = "\n\n".join(parts)
    if not reasoning:
        reasoning = _salvage_reasoning(raw, answer, stances)

    # Last resort: the model named the option in prose instead.
    if answer is None:
        m2 = re.search(rf"\b(?:option|answer)\s+(?:is\s+)?\(?({keys})\)?\b",
                       raw, re.I)
        if m2:
            answer = m2.group(1).upper()
    return answer, confidence, stances, reasoning


_CITE_GROUP = re.compile(r"\[([^\]\[]*?S\s*\d+[^\]\[]*)\]", re.I)
_CITE_RANGE = re.compile(r"S?\s*(\d+)\s*[-–—]\s*S?\s*(\d+)", re.I)
_CITE_ONE = re.compile(r"S\s*(\d+)", re.I)


def cited_indices(text: str, n: int) -> list[int]:
    """Pull extract numbers out of citations like [S2], [S2, S4], [S2-S4].

    Models write ranges with any of three dash characters, and a missed range
    used to silently fall back to citing unrelated extracts.
    """
    seen: set[int] = set()
    out: list[int] = []

    def take(i: int) -> None:
        if 1 <= i <= n and i not in seen:
            seen.add(i)
            out.append(i)

    for group in _CITE_GROUP.finditer(text):
        body = group.group(1)
        consumed: set[int] = set()
        for rng in _CITE_RANGE.finditer(body):
            lo, hi = int(rng.group(1)), int(rng.group(2))
            if lo <= hi <= lo + 6:
                for i in range(lo, hi + 1):
                    take(i)
                consumed.update({lo, hi})
        for one in _CITE_ONE.finditer(body):
            i = int(one.group(1))
            if i not in consumed:
                take(i)
    return out


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class Solver:
    def __init__(self, retriever: Retriever, llm=None):
        self.ret = retriever
        self.llm = llm
        self.scorer = EvidenceScorer(retriever)

    def answer(self, question: str, options: dict[str, str] | None = None,
               stream: bool = False) -> Answer:
        options = options or {}
        evidence = self.ret.gather_evidence(question, options)

        if options:
            return self._answer_mcq(question, options, evidence, stream)
        return self._answer_open(question, evidence, stream)

    # -- multiple choice ---------------------------------------------------
    def _answer_mcq(self, question: str, options: dict[str, str],
                    evidence: list[Chunk], stream: bool) -> Answer:
        verdicts = self.scorer.rank(question, options, evidence)
        ranked = sorted(verdicts, key=lambda v: -v.score)
        negative = bool(_NEGATIVE_Q.search(question))
        # For "which is NOT true", the weakest-supported option is the answer.
        heuristic_pick = (ranked[-1].letter if negative and len(ranked) > 1
                          else ranked[0].letter)

        if self.llm is not None and self.llm.available:
            prompt = build_mcq_prompt(question, options, evidence)
            raw = self.llm.chat(_SYSTEM, prompt, stream=stream)
            letter, confidence, stances, reasoning = parse_llm_answer(raw, options)

            for v in verdicts:
                if v.letter in stances:
                    v.stance, v.note = stances[v.letter]

            if letter is None:
                letter, confidence = heuristic_pick, "LOW"
                reasoning = (reasoning + "\n\n(The model's reply did not name a "
                             "letter, so the evidence scorer decided.)").strip()
                mode = "llm+fallback"
            else:
                mode = "llm"

            agreement = ("evidence scorer agrees" if letter == heuristic_pick
                         else f"evidence scorer leaned {heuristic_pick}")
            # Quote what justified the *winning* option, not every extract the
            # model touched while ruling the others out.
            focus = stances.get(letter, ("", ""))[1] if letter else ""
            why_m = re.search(r"WHY\s*[:\-]\s*(.+)$", raw, re.S | re.I)
            if why_m:
                focus += " " + why_m.group(1)
            idx = (cited_indices(focus, len(evidence))
                   or cited_indices(raw, len(evidence)))
            citations = self._citations(question, evidence, idx, options.get(letter, ""))
            return Answer(question, options, letter, options.get(letter, ""),
                          confidence, reasoning, verdicts, citations, evidence,
                          mode, agreement)

        # Evidence-only path.
        letter = heuristic_pick
        top, second = ranked[0].score, (ranked[1].score if len(ranked) > 1 else 0.0)
        margin = (top - second) / top if top > 0 else 0.0
        confidence = "HIGH" if margin > 0.45 and top > 0.3 else (
            "MEDIUM" if margin > 0.18 else "LOW")
        reasoning = self._explain_scores(verdicts, negative)
        citations = self._citations(question, evidence, [], options.get(letter, ""))
        return Answer(question, options, letter, options.get(letter, ""),
                      confidence, reasoning, verdicts, citations, evidence,
                      "evidence", None)

    def _explain_scores(self, verdicts: list[OptionVerdict], negative: bool) -> str:
        lines = ["Scored each option by how strongly the retrieved passages "
                 "support its wording:"]
        for v in sorted(verdicts, key=lambda v: -v.score):
            lines.append(f"  {v.letter}: support {v.score:.2f} - {v.stance.lower()}, {v.note}")
        lines.append("Chose the least-supported option because the question asks "
                     "for the exception." if negative else
                     "Chose the option with the strongest textual support.")
        return "\n".join(lines)

    # -- open question -----------------------------------------------------
    def _answer_open(self, question: str, evidence: list[Chunk],
                     stream: bool) -> Answer:
        if self.llm is not None and self.llm.available:
            raw = self.llm.chat(_SYSTEM, build_open_prompt(question, evidence),
                                stream=stream)
            idx = cited_indices(raw, len(evidence))
            citations = self._citations(question, evidence, idx, "")
            return Answer(question, {}, None, "", "MEDIUM",
                          re.sub(r"\s*\[S\d+\]", "", raw).strip(),
                          [], citations, evidence, "llm")

        summary = "\n\n".join(
            f"- ({ch.label}) {self.ret.best_sentence(ch, question)}"
            for ch in evidence[:4])
        return Answer(question, {}, None, "", "LOW",
                      "No local model is installed, so here are the passages "
                      "that best match your question:\n\n" + summary,
                      [], self._citations(question, evidence, [], ""),
                      evidence, "evidence")

    # -- citations ---------------------------------------------------------
    def _citations(self, question: str, evidence: list[Chunk],
                   cited: list[int], option_text: str) -> list[tuple[str, str]]:
        """Quotes pulled from the retriever's records, not from the model."""
        query = f"{question} {option_text}".strip()
        chosen = [evidence[i - 1] for i in cited] if cited else evidence[:4]
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for ch in chosen:
            quote = self.ret.best_sentence(ch, query)
            # Overlapping chunks can yield the same sentence twice; citing the
            # same line from the same page twice is noise, not corroboration.
            key = " ".join(quote.lower().split())[:120]
            if key in seen:
                continue
            seen.add(key)
            out.append((ch.label, quote))
            if len(out) >= 3:
                break
        return out
