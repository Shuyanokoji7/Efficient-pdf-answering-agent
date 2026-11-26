"""Hybrid retrieval over the chunked article.

Three scorers are fused because each covers the others' blind spots:

* **BM25** on stemmed words - precise on the names and terms that decide
  factual questions ("Ravi Varma", "oleograph", "bhadralok").
* **Character 3-5 grams (TF-IDF)** - tolerant of this scan's OCR damage, where
  "Varma" prints as "Warma" and "Shilpa" as "ShiZpa". Word matching misses
  those outright; sub-word matching still lands on the right page.
* **Sentence embeddings** - the one signal that answers interpretive
  questions. A question about "the author's view of artisan decline" shares
  almost no vocabulary with the paragraph that argues it, so both lexical
  scorers miss; the embedding matches on meaning instead.

Rankings are fused with Reciprocal Rank Fusion, which combines orderings
without needing the three score scales to be comparable.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from . import config as C
from .ingest import Chunk, make_search_text

# Words too common in this document to carry signal.
_STOP = set("""
a an the and or but if then than that this these those of in on at to for from by with
without within into onto over under about as is are was were be been being am do does did
doing have has had having it its it's they them their there here which who whom whose what
when where why how all any both each few more most other some such no nor not only own same
so too very can will just should now also between during against while because
""".split())


def _stem(word: str) -> str:
    """Deliberately conservative suffix stripping - no over-merging."""
    for suf in ("ities", "ement", "ness", "ions", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            base = word[: -len(suf)]
            if suf == "ies":
                return base + "y"
            return base
    return word


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9'\-]*", make_search_text(text))
    out = []
    for t in toks:
        t = t.strip("-'")
        if len(t) < 2:
            continue
        if not keep_stop and t in _STOP:
            continue
        out.append(_stem(t))
    return out


class BM25:
    """Okapi BM25. Small corpus, so a plain dict index is plenty."""

    def __init__(self, docs: Sequence[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf: list[Counter] = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }

    def scores(self, query: list[str]) -> list[float]:
        out = [0.0] * self.N
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = self.doc_len[i] or 1
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings=None, embedder=None):
        self.chunks = chunks
        self._pos = {c.cid: i for i, c in enumerate(chunks)}
        corpus = [c.search_text for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in corpus])
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            min_df=1, sublinear_tf=True, lowercase=True,
        )
        self.char_mat = self.char_vec.fit_transform(corpus)
        self.idf = self.bm25.idf
        # Dense signal is optional: everything still works without it.
        self.embeddings = embeddings
        self.embedder = embedder

    @property
    def has_dense(self) -> bool:
        return (self.embeddings is not None and self.embedder is not None
                and self.embedder.available)

    # -- scoring ----------------------------------------------------------
    def _dense_scores(self, query: str) -> list[float] | None:
        if not self.has_dense:
            return None
        try:
            qv = self.embedder.encode([query], is_query=True)[0]
        except Exception:
            return None
        # Rows are L2-normalised, so this dot product is cosine similarity.
        return (self.embeddings @ qv).tolist()

    def search(self, query: str, k: int = 6) -> list[tuple[Chunk, float]]:
        """Fuse the available rankings and return the top k chunks."""
        word_scores = self.bm25.scores(tokenize(query))
        qv = self.char_vec.transform([make_search_text(query)])
        char_scores = (self.char_mat @ qv.T).toarray().ravel().tolist()
        dense_scores = self._dense_scores(query)
        n = len(self.chunks)

        def ranks(scores):
            return {i: r for r, i in enumerate(
                sorted(range(n), key=lambda i: -scores[i]), start=1)}

        word_rank, char_rank = ranks(word_scores), ranks(char_scores)
        dense_rank = ranks(dense_scores) if dense_scores else None

        w_word, w_char, w_dense = C.W_WORD, C.W_CHAR, C.W_DENSE
        if dense_rank is None:
            # Redistribute the dense weight over the lexical signals.
            total = w_word + w_char
            w_word, w_char = w_word / total, w_char / total

        fused = []
        for i in range(n):
            lexical_miss = word_scores[i] <= 0 and char_scores[i] < 0.04
            dense_miss = dense_rank is None or dense_scores[i] < 0.45
            # Drop a chunk only when *every* signal ignores it.
            if lexical_miss and dense_miss:
                continue
            s = w_word * _rrf(word_rank[i]) + w_char * _rrf(char_rank[i])
            if dense_rank is not None:
                s += w_dense * _rrf(dense_rank[i])
            fused.append((i, s))

        fused.sort(key=lambda x: -x[1])
        return [(self.chunks[i], s) for i, s in fused[:k]]

    # -- context continuity ------------------------------------------------
    def _neighbours(self, chunk: Chunk, span: int = 1) -> list[Chunk]:
        """Chunks immediately before and after, within the same section.

        An argument rarely fits in one 900-character window. Pulling in the
        neighbours keeps the author's reasoning intact instead of handing the
        model a sentence torn out of its paragraph.
        """
        i = self._pos[chunk.cid]
        out = []
        for j in range(i - span, i + span + 1):
            if j == i or not (0 <= j < len(self.chunks)):
                continue
            other = self.chunks[j]
            if other.kind == chunk.kind and abs(other.pdf_page - chunk.pdf_page) <= 1:
                out.append(other)
        return out

    # -- evidence assembly for a multiple-choice question -----------------
    def gather_evidence(self, question: str, options: dict[str, str] | None = None,
                        max_items: int = None) -> list[Chunk]:
        """Collect evidence for the question *and* for each option separately.

        Searching per option matters: a distractor often has its own passage
        in the article, and seeing it is what lets the model rule the option
        out rather than merely fail to confirm it.
        """
        max_items = max_items or C.MAX_EVIDENCE
        picked: dict[str, float] = {}
        order: dict[str, Chunk] = {}

        def add(hits, weight):
            for rank, (chunk, _score) in enumerate(hits, start=1):
                prev = picked.get(chunk.cid, 0.0)
                picked[chunk.cid] = prev + weight * _rrf(rank, k=10)
                order[chunk.cid] = chunk

        add(self.search(question, k=C.TOP_K_QUESTION), weight=1.0)
        for letter, text in (options or {}).items():
            add(self.search(f"{question} {text}", k=C.TOP_K_PER_OPTION), weight=0.9)
            # The option on its own, to surface a passage that refutes it.
            add(self.search(text, k=2), weight=0.5)

        ranked = sorted(picked.items(), key=lambda kv: -kv[1])

        # Give the strongest few hits their surrounding context.
        if C.NEIGHBOUR_EXPANSION:
            for cid, _ in ranked[:4]:
                for nb in self._neighbours(order[cid], C.NEIGHBOUR_EXPANSION):
                    if nb.cid not in picked:
                        picked[nb.cid] = picked[cid] * 0.35
                        order[nb.cid] = nb
            ranked = sorted(picked.items(), key=lambda kv: -kv[1])

        out: list[Chunk] = []
        used = 0
        for cid, _ in ranked:
            chunk = order[cid]
            if out and used + len(chunk.text) > C.MAX_EVIDENCE_CHARS:
                continue
            out.append(chunk)
            used += len(chunk.text)
            if len(out) >= max_items:
                break
        # Reading order makes the evidence block easier for the model to follow.
        out.sort(key=lambda c: (c.pdf_page, self._pos[c.cid]))
        return out

    def char_similarity(self, text: str, chunks: list[Chunk]) -> list[float]:
        """Cosine similarity of `text` to each chunk at the character level.

        Catches the morphological near-misses that token matching drops -
        "migrated"/"migrant", "village"/"villagers".
        """
        if not chunks:
            return []
        qv = self.char_vec.transform([make_search_text(text)])
        rows = [self._pos[c.cid] for c in chunks]
        return (self.char_mat[rows] @ qv.T).toarray().ravel().tolist()

    # -- quote extraction --------------------------------------------------
    def best_sentence(self, chunk: Chunk, query: str, max_chars: int = 320) -> str:
        """The one sentence in a chunk that best matches the query."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text)
                     if len(s.strip()) > 25]
        if not sentences:
            return chunk.text[:max_chars]
        qt = set(tokenize(query))
        best, best_score = sentences[0], -1.0
        for sent in sentences:
            st = tokenize(sent)
            if not st:
                continue
            overlap = sum(self.idf.get(t, 0.6) for t in set(st) & qt)
            score = overlap / (1 + 0.012 * len(st))      # mild length penalty
            if score > best_score:
                best, best_score = sent, score
        return best if len(best) <= max_chars else best[:max_chars].rsplit(" ", 1)[0] + "..."
