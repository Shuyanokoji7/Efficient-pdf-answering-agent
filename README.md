# PDF Agent — offline Q&A over the Guha Thakurta print-iconography article

An offline agent that answers questions — including multiple-choice questions —
about one scholarly article, explains its reasoning, and cites the page it
relied on.

> Tapati Guha Thakurta, *"Artists, Artisans and Mass Picture Production in Late
> Nineteenth- and Early Twentieth-Century Calcutta: the Changing Iconography of
> Popular Prints"*, **South Asia Research** 8(1), May 1988, pp. 3–45.

Everything runs on your CPU. After the one-time model download, no network
connection is used.

---

## Quick start

```bash
python ask.py
```

That is all. The index builds itself on first run (a few seconds), then you get
a prompt. Type a question, press **Enter twice**.

```
> Why does the author place 'art' in quotation marks?
  A) She is quoting nineteenth-century Bengali sources
  B) She treats the category as socially constructed and contested
  C) She is translating Bengali terms
  D) She is marking an obsolete spelling
```

```
  ANSWER:  B) She treats the category as socially constructed and contested
  confidence HIGH | evidence scorer agrees

  Reasoning
    The author argues that "high" and "low" art are socially and ideologically
    constructed, not fixed... [S2]

  Option by option
       A: not supported
    -> B: stated
       C: not supported
       D: not supported

  Where this comes from
    article p. 4
      "The assumptions and judgments, about which products can be posited as
      'works of art' and which cannot, are relative, and need to be located
      socially and ideologically in the specific milieu in which they emerge."
```

---

## Why this design, and not fine-tuning

You asked to "train the model on this PDF". For a document this size, training
is the wrong tool and would make the answers worse:

- The article is **67,000 characters** — about 17,000 tokens. Fine-tuning on a
  corpus that small teaches a model the author's *style*, not her *facts*, and
  reliably induces hallucination.
- A fine-tuned model **cannot cite anything**. Your requirement for a reference
  rules it out on its own: once facts are baked into weights, there is no page
  to point back to.
- Fine-tuning a useful-sized model needs far more than 16 GB of RAM and a GPU.

Instead the agent **retrieves** the relevant passages and reasons over them.
This is how a careful reader answers an exam question: find the passage, weigh
each option against it, quote the line that settles it. It is more accurate
than fine-tuning here, it runs in 16 GB, and every answer is traceable.

---

## How it works

```
  PDF ──► ingest ──► 150 passages ──► three-way retrieval ──► local LLM ──► answer
          (clean)    (page-tagged)     (words + chars + meaning)    (reasons)   (+ citation)
```

### 1. Ingestion (`pdfagent/ingest.py`)

This PDF is a 1988 scan, and its text layer is damaged in specific ways that
would wreck naive retrieval. Each is repaired:

| Problem in the scan | Repair |
|---|---|
| Running header on all 43 pages (`Tapati Guha Thakurta`) | stripped — except page 1, where those words are the real title |
| Words split across lines (`cult-\nural`) | rejoined using a vocabulary built from the document itself, so genuine compounds (`Bat-tala`) survive |
| SGML leftovers (`&dquo;`) | converted back to real quotation marks |
| OCR speckle on the 22 plate pages (`~~ ~ nl~ ,~7`) | filtered by letter-ratio |
| Letter confusions (`Ravi Warma`, `ShiZpa`) | normalised **for search only** — displayed quotes stay verbatim |

The result is 150 passages, each tagged with where it came from, so citations
name a real location:

- **87** article passages → `article p. 14`
- **41** endnotes, split on their numbers → `endnote 27 (p. 22)`
- **22** plate captions → `caption to Figure 7a (p. 35)`

### 2. Retrieval (`pdfagent/retriever.py`)

Three scorers are fused by Reciprocal Rank Fusion, because each fails where the
others work:

- **BM25** over stemmed words — precise on names and terms (`oleograph`,
  `bhadralok`).
- **Character 3–5 grams** — survives the OCR damage. A query for
  *Shilpa-pushpanjali* still finds the caption printed as *ShiZpa-pushpaiyaZi*.
- **Sentence embeddings** (BGE-base) — the signal that makes interpretive
  questions work. A question about *"the author's view of artisan decline"*
  shares almost no words with the paragraph arguing it; the embedding matches
  on meaning instead.

Two further steps matter for questions about implied meaning:

- **Per-option retrieval.** Each option gets its own search, so the model sees
  the passage that *refutes* a distractor rather than merely failing to confirm
  it.
- **Neighbour expansion.** The passages on either side of a strong hit are
  pulled in too — an argument rarely fits in one 900-character window, and
  reasoning about a claim torn out of its paragraph is how readers go wrong.

### 3. Reasoning (`pdfagent/solver.py`)

The model is instructed to read for the *argument*, not the vocabulary: what
claim is being advanced, what the author's hedges and scare quotes reveal, and
what follows logically from what she states. It labels each option
`STATED` / `IMPLIED` / `CONTRADICTED` / `NOT SUPPORTED` before committing.

**Citations never come from the model.** The model names which extract decided
it; the quote itself is pulled from the retriever's own records. A quoted
sentence therefore always exists on the page it claims to be on.

An independent **evidence scorer** solves the same question by lexical support
alone and its pick is reported alongside. When the two disagree, that is a real
signal the question is hard — treat the answer with more caution.

### Measured accuracy

On the eight questions in `sample_questions.txt` — deliberately weighted toward
interpretation rather than lookup, including one negative ("which does the
article **not** claim") — the default model scored:

**8 / 8 correct, every one at HIGH confidence**, averaging 95 s per question.

Three of those eight cannot be answered by matching words at all: why the
author brackets *'art'* in quotation marks, what she takes the engravers'
copyright notices to *show*, and what her larger argument about the high/low
boundary actually is. That is the capability the embedding retrieval and the
argument-focused prompt exist to deliver.

Run it yourself:

```bash
python ask.py -f sample_questions.txt
```

---

## Models

```bash
python get_model.py --list          # see the options
python get_model.py --tier thinking # download a different one
```

| Tier | Size | Speed on your machine | Best for |
|---|---|---|---|
| `fast` | 1.9 GB | ~70 s | factual recall |
| `balanced` *(installed)* | 2.5 GB | ~100 s | **default** — strong general reasoning |
| `thinking` *(installed)* | 2.5 GB | ~7 min | hardest inference questions; reasons step by step first |
| `large` | 4.7 GB | ~3.5 min | more world knowledge |

Plus `bge-base-en-v1.5` (118 MB) for semantic search — already installed, and
worth keeping whichever chat model you use.

Measured on this machine (Ryzen 7 5800HS, 8 cores, no GPU): **~33 tokens/second
reading**, **~9.6 tokens/second writing**. Reading the evidence dominates the
clock, which is why the evidence window is budgeted rather than maximised.

**If answers feel shallow on interpretive questions**, this is the single best
change:

```bash
python ask.py --tier thinking
```

It reasons at length before answering, and its scratchpad is hidden — you see
only the conclusion. Both it and the default are already installed.

Be warned that it is genuinely slow: **around 7 minutes per question**, because
it writes two to three thousand tokens of reasoning before committing. In
testing it reached the same answers as the default model on these questions.
Reach for it when the default gives `LOW` confidence, or when the two
reasoners disagree — not as your everyday setting.

---

## Commands

| Command | Does |
|---|---|
| `/help` | command list |
| `/sources` | what the agent indexed |
| `/status` | model, index, evidence budget |
| `/last` | every extract used for the last answer, in full |
| `/quote 3` | print extract 3 in full |
| `/deep on` | widen the evidence window (slower, better on broad questions) |
| `/quit` | leave |

### Other ways to run it

```bash
python ask.py --tier thinking            # deepest reasoning, slowest
python ask.py --deep                     # start with the wide window
python ask.py -q "your question here"    # one-shot
python ask.py -f sample_questions.txt    # batch — blank line between questions
python ask.py -m path/to/model.gguf      # pick a specific model
python build_index.py                    # rebuild after changing the PDF
```

---

## Reading the output

- **confidence** — `HIGH` / `MEDIUM` / `LOW`, from the model, or from the
  margin between options when no model is installed.
- **evidence scorer agrees / leaned X** — the independent lexical check.
  Disagreement means the question turns on interpretation rather than wording.
- **`[llm, 10 extracts, 93s]`** — which reasoner ran, how much evidence it saw,
  how long it took. `evidence` instead of `llm` means no model was loaded.

---

## Honest limits

- **It only knows this article.** Questions about anything else will be
  answered from these 43 pages or not at all.
- **The evidence scorer alone is weak** at interpretive questions — it matches
  words, and cannot tell which artist is "the South Indian one". It is a
  backstop for when no model is installed, and a disagreement signal otherwise.
  Keep a chat model installed.
- **Figure numbers for three plates** (1a, 5a, 7b) were destroyed in the scan;
  those captions cite by page only.
- **The scan has OCR errors** the agent works around but cannot fix in quoted
  text — you will occasionally see `Ravi Warma` or `idenLifiably` inside a
  quotation. That is what is printed in the source file.
- **It is CPU-only and not fast.** Around 90 seconds per question is normal.

## Layout

```
ask.py                  chat / one-shot / batch entry point
build_index.py          rebuild the index from the PDF
get_model.py            download models
sample_questions.txt    eight worked examples
pdfagent/
  config.py             paths, budgets, model tiers
  ingest.py             PDF -> clean, page-tagged passages
  retriever.py          BM25 + char n-grams + embeddings, fused
  embed.py              semantic embeddings, cached
  llm.py                local GGUF runtime
  solver.py             MCQ reasoning, evidence scorer, citations
  cli.py                terminal interface
index/                  built artifacts (regenerable)
models/                 downloaded .gguf files
```

## Requirements

Python 3.12 with `PyMuPDF`, `scikit-learn`, `numpy` (already present) and
`llama-cpp-python` (installed from the prebuilt CPU wheel):

```bash
pip install llama-cpp-python==0.3.19 \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```
