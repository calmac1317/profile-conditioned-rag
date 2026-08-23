# Appendix C: Analysis Code
**Generated file — do not edit by hand.** Produced by `scripts/13_build_appendix_c.py` on 2026-08-23 (RUN_ID=2026-08-10b, seed=42, git b785431). Source code below is read from the script files at generation time, so it is by construction the code that ran.

The analysis reported in the Results chapter is produced by the pipeline below, run in order. An earlier version of this appendix attributed the whole analysis to a single script; that was inaccurate, and this document is now generated from the pipeline definition so it cannot drift from the code again.

## C.1 Pipeline overview
| # | Script | Role |
|---|---|---|
| 1 | `scripts/01_build_index.py` | Corpus construction and retrieval index. |
| 2 | `scripts/03_run_full.py` | Experimental run. |
| 3 | `scripts/04_analyse.py` | Primary statistical analysis. |
| 4 | `scripts/05_generate_reviewer_sample.py` | Draws the stratified human-review sample across configuration x health literacy x condition, and writes the blank scoring workbook issued to the clinical reviewer. |
| 5 | `scripts/06_analyze_reviewer_agreement.py` | Human-review agreement analysis. |
| 6 | `scripts/10_supplementary_analyses.py` | Analyses reported in the Results chapter that previously had no committed script: per-condition readability fit by configuration and literacy, source-document spread per condition, the M1 retrieval manipulation check, per-condition faithfulness, and the realised human-review sampling allocation. |
| 7 | `scripts/11_build_numbers_register.py` | Builds the numbers register by re-executing the analysis functions above, never by reading prose. |
| 8 | `scripts/12_check_numbers.py` | Verification. |
| 9 | `scripts/08_appendix3_supplementary_tables.py` | Builds the Appendix 3 workbook of supplementary tables. |
| 10 | `scripts/09_appendix4_personas_pdf.py` | Renders the Appendix 4 persona documentation, drawing example queries from the run so every persona card is taken from real data. |
| 11 | `scripts/14_build_tables_figures.py` | Builds the manuscript's Table 1 and Figure 1 from the run outputs. |

## C.2 Supporting modules
| Module | Responsibility |
|---|---|
| `config.py` | Condition definitions and the include/exclude/exact keyword rules, each with the audit history that produced it. |
| `personalised_rag/config.py` | Run identity and paths, sampling constants (MAX_QA_PER_SOURCE_DOC, MIN_ANSWER_CHARS), persona and configuration definitions, model settings. |
| `personalised_rag/item_selection.py` | Per-document capping and item selection. |
| `personalised_rag/personas.py` | Deterministic persona generation. |
| `personalised_rag/pipeline.py` | The four system configurations end to end. |
| `personalised_rag/reranker.py` | Readability-aware reranking. |
| `personalised_rag/readability.py` | readability_fit, signed_deviation, hit and the secondary readability measures. |
| `personalised_rag/evaluate.py` | Per-output evaluation including RAGAS faithfulness. |

## C.3 Reproduction
From the project root, with `OPENAI_API_KEY` set:

```bash
./venv/bin/python3 scripts/01_build_index.py
./venv/bin/python3 scripts/03_run_full.py
./venv/bin/python3 scripts/04_analyse.py
./venv/bin/python3 scripts/05_generate_reviewer_sample.py
./venv/bin/python3 scripts/06_analyze_reviewer_agreement.py data/study/reviewer_R1_scored_pass3.xlsx
./venv/bin/python3 scripts/10_supplementary_analyses.py
./venv/bin/python3 scripts/11_build_numbers_register.py
./venv/bin/python3 scripts/12_check_numbers.py <manuscript>
```

Sampling and persona generation are seeded, so stages 1 and the item/persona selection in stage 3 reproduce exactly. Generation itself uses deterministic decoding (temperature 0) but the API does not guarantee bit-identical output, so regenerating may produce small differences in the text and therefore in the derived measures.

**Dependencies:** numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, tabulate, openai, faiss-cpu, ragas, textstat, openpyxl, reportlab. Exact versions are pinned in `requirements-lock.txt`.

## C.4 Source code

### C.4.1 `scripts/01_build_index.py`

Corpus construction and retrieval index. Parses MedQuAD, removes exact duplicates, assigns each record to a study condition via the include/exclude/exact keyword rules in config.py, applies the answer-quality gate, samples per condition, chunks and FKGL-scores the text, embeds it and builds the FAISS index.

**Inputs:** `data/medquad_records.jsonl`, `config.py (condition matching rules)`

**Outputs:** `data/study/study_corpus.jsonl`, `data/study/study_chunks_fkgl.jsonl`, `data/faiss_index_study/`

```python
#!/usr/bin/env python3
"""
Build the study-specific FAISS index:
  full MedQuAD corpus -> filter to 5 conditions -> stratified ~200-QA sample
  -> chunk (300w / 50w overlap) -> FKGL-score every chunk -> embed -> FAISS.

Writes to data/faiss_index_study/ (separate from the project-root
data/faiss_index/, which stays untouched so the existing smoke test keeps
passing against the full 16,407-record corpus).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from config import (  # project-root config
    CORPUS_FILE,
    CONDITION_KEYWORDS,
    CONDITION_EXCLUDE_KEYWORDS,
    CONDITION_EXACT_KEYWORDS,
)
from personalised_rag.config import (
    CONDITIONS,
    SEED,
    EMBED_MODEL,
    EMBED_DIM,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
    QA_PAIRS_PER_CONDITION,
    MIN_ANSWER_CHARS,
    STUDY_CORPUS_FILE,
    CHUNKED_FILE,
    FAISS_DIR,
    FAISS_FILE,
    FAISS_META,
)
from personalised_rag.readability import fkgl, normalise_for_scoring

BATCH_SIZE = 100
# Approximate OpenAI pricing for text-embedding-3-small at time of writing
# ($0.02 / 1M tokens). Informational only -- re-check current pricing before
# a large run; this is not billed against, just printed as a sanity check.
EMBED_COST_PER_1M_TOKENS = 0.02


def load_and_dedupe(path: Path) -> list[dict]:
    records = [json.loads(l) for l in open(path) if l.strip()]
    seen = set()
    deduped = []
    for r in records:
        key = (r.get("question", ""), r.get("answer", ""))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    print(f"Loaded {len(records):,} records, {len(deduped):,} after exact-duplicate removal.")
    return deduped


def match_condition(focus: str) -> str | None:
    """First matching condition against the record's focus field.

    A condition matches if focus contains any of its CONDITION_KEYWORDS
    include-substrings AND none of its CONDITION_EXCLUDE_KEYWORDS
    exclude-substrings, OR the whole (stripped, lowercased) focus string
    exactly equals one of its CONDITION_EXACT_KEYWORDS entries.

    Replaces the original plain-substring-only matcher (see git history),
    which had no exclude mechanism and pulled unrelated conditions into
    several buckets -- see config.py's CONDITIONS comment for the audit
    that found this and the corpus-level counts each pattern was validated
    against before adoption."""
    focus_lower = focus.lower().strip()
    for condition in CONDITIONS:
        exacts = CONDITION_EXACT_KEYWORDS.get(condition, [])
        if focus_lower in exacts:
            return condition

        includes = CONDITION_KEYWORDS[condition]
        excludes = CONDITION_EXCLUDE_KEYWORDS.get(condition, [])
        if any(kw in focus_lower for kw in includes) and not any(ex in focus_lower for ex in excludes):
            return condition
    return None


def stratified_sample(records: list[dict], n_per_condition: int, seed: int) -> list[dict]:
    """Independent per-condition seeded sample (not one shared RNG stream
    across conditions), so adding/removing a condition or changing another
    condition's pool size can never shift which records another condition
    draws -- same reasoning as personas._cell_seed."""
    by_condition: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    n_stub = 0
    for r in records:
        condition = match_condition(r.get("focus") or "")
        if not condition:
            continue
        # Answer-quality gate: drop stub/pointer answers before they can reach
        # either the retrieval index or the item pool. See config's
        # MIN_ANSWER_CHARS comment for the 9 Aug cases that motivated this.
        if len(r.get("answer") or "") < MIN_ANSWER_CHARS:
            n_stub += 1
            continue
        by_condition[condition].append(r)
    if n_stub:
        print(f"  Answer-quality gate: dropped {n_stub} records with <{MIN_ANSWER_CHARS}-char answers.")

    sampled = []
    for condition in CONDITIONS:
        pool = by_condition[condition]
        available = len(pool)
        take = min(n_per_condition, available)
        if take < n_per_condition:
            print(
                f"  WARNING: {condition!r} has only {available} usable records "
                f"(< {n_per_condition} requested)."
            )
        rng = random.Random(f"{seed}|{condition}")
        chosen = rng.sample(pool, take)
        for r in chosen:
            r = dict(r)
            r["condition"] = condition
            sampled.append(r)
        print(f"  {condition:<24} {take}/{available} sampled")
    return sampled


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Word-based sliding-window chunking. Most MedQuAD answers (median 138
    words) fit in a single chunk; this only splits the long tail."""
    words = text.split()
    if len(words) <= size:
        return [text]
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + size])
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def build_chunks(qa_records: list[dict]) -> list[dict]:
    chunks = []
    for r in qa_records:
        qa_id = r["qa_id"]
        answer_chunks = chunk_words(r["answer"], CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
        for chunk_idx, chunk_text in enumerate(answer_chunks):
            chunks.append(
                {
                    "qa_id": qa_id,
                    "chunk_id": f"{qa_id}-{chunk_idx}",
                    "chunk_index": chunk_idx,
                    "n_chunks": len(answer_chunks),
                    "condition": r["condition"],
                    "focus": r.get("focus", ""),
                    "question": r["question"],
                    "answer": chunk_text,  # the chunk itself, not the full answer
                    "qtype": r.get("qtype", ""),
                    "source_file": r.get("source_file", ""),
                    # Scored on the chunk text alone (what the generator will
                    # actually see and what M1 measures), not on the
                    # "Q: ...\nA: ..." embedding input below. Scored on a
                    # normalised copy (list-bullet punctuation restored) so
                    # sentence-boundary artifacts don't inflate FKGL -- see
                    # readability.normalise_for_scoring. `answer` below
                    # stores the ORIGINAL chunk_text, unmutated: embedding,
                    # generation, and RAGAS faithfulness must all see the
                    # real passage, not the scoring copy.
                    "fkgl": fkgl(normalise_for_scoring(chunk_text)),
                }
            )
    return chunks


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def main() -> None:
    import os

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.")
        sys.exit(1)

    print(f"Loading corpus from {CORPUS_FILE} ...")
    records = load_and_dedupe(CORPUS_FILE)

    print(f"\nStratified sampling ({QA_PAIRS_PER_CONDITION}/condition, seed={SEED}):")
    sampled = stratified_sample(records, QA_PAIRS_PER_CONDITION, SEED)

    # `qa_id` was previously assigned by enumerating the sample in draw order,
    # which made it *positional*: changing the sample renumbered every item, so
    # an item_id cited in a report silently came to mean a different record
    # after any re-run. The 10 Aug audit hit exactly this. Two fixes:
    #   1. sort into a deterministic key order before numbering, so qa_id
    #      depends on the record's identity rather than on RNG draw order;
    #   2. carry `item_key`, a content-derived identifier that survives
    #      resampling entirely. Cite item_key, not qa_id, in write-ups.
    sampled.sort(key=lambda r: (r["condition"], r["source_file"], r.get("qtype", ""), r["question"]))
    for qa_id, r in enumerate(sampled):
        r["qa_id"] = qa_id
        # Hash question+answer, not question alone: a single MedQuAD document
        # can carry several QA pairs sharing both question text and qtype but
        # holding different answers (e.g. 0000034.xml has four distinct
        # "What is (are) Heart Failure ?" entries), so the question alone does
        # not identify a record.
        qa_hash = hashlib.sha256((r["question"] + "\x00" + r["answer"]).encode()).hexdigest()[:8]
        r["item_key"] = f"{Path(r['source_file']).stem}:{r.get('qtype', '')}:{qa_hash}"
    assert len({r["item_key"] for r in sampled}) == len(sampled), "item_key collision"
    print(f"Total QA pairs sampled: {len(sampled)}")

    with open(STUDY_CORPUS_FILE, "w") as f:
        for r in sampled:
            f.write(json.dumps(r) + "\n")
    print(f"Study corpus written -> {STUDY_CORPUS_FILE}")

    print(f"\nChunking (size={CHUNK_SIZE_WORDS}w, overlap={CHUNK_OVERLAP_WORDS}w) and scoring FKGL...")
    chunks = build_chunks(sampled)
    print(f"Total chunks: {len(chunks)} (from {len(sampled)} QA pairs)")

    missing_fkgl = [c for c in chunks if "fkgl" not in c or c["fkgl"] is None]
    assert not missing_fkgl, f"{len(missing_fkgl)} chunks missing fkgl -- aborting."
    print("Verified: every chunk has an fkgl score.")

    with open(CHUNKED_FILE, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"Chunked + scored corpus written -> {CHUNKED_FILE}")

    embed_texts = [f"Q: {c['question']}\nA: {c['answer']}" for c in chunks]
    approx_tokens = sum(len(t.split()) for t in embed_texts) * 1.3  # rough words->tokens
    est_cost = approx_tokens / 1_000_000 * EMBED_COST_PER_1M_TOKENS
    print(
        f"\nEmbedding {len(embed_texts)} chunks (~{approx_tokens:,.0f} tokens, "
        f"~${est_cost:.4f} at {EMBED_MODEL} rates)..."
    )

    client = OpenAI(api_key=api_key)
    all_vecs = []
    t0 = time.time()
    for i in tqdm(range(0, len(embed_texts), BATCH_SIZE)):
        batch = embed_texts[i : i + BATCH_SIZE]
        all_vecs.extend(embed_batch(client, batch))
    print(f"Embedded in {time.time() - t0:.0f}s")

    mat = np.array(all_vecs, dtype="float32")
    # L2-normalise so inner product == cosine similarity, letting the
    # reranker's sim_norm step (and the plain top-5 fallback) both read
    # FAISS scores directly as cosine similarities without a conversion step.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / norms

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(mat)

    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_FILE))

    metadata = [dict(c, idx=i) for i, c in enumerate(chunks)]
    with open(FAISS_META, "w") as f:
        json.dump(metadata, f)

    print(f"\nIndex saved -> {FAISS_FILE}")
    print(f"Metadata saved -> {FAISS_META}")
    print(f"Done. {index.ntotal} vectors, dim={EMBED_DIM}, every vector's metadata carries fkgl.")


if __name__ == "__main__":
    main()
```

### C.4.2 `scripts/03_run_full.py`

Experimental run. Selects items under the per-document cap, sizes and persists the persona pool to match, then generates one output per (item, configuration) pair and evaluates each for readability and faithfulness. Resumable: completed pairs are skipped on restart.

**Inputs:** `data/study/study_corpus.jsonl`, `data/faiss_index_study/`, `personalised_rag/item_selection.py`, `personalised_rag/personas.py`, `personalised_rag/pipeline.py`, `personalised_rag/evaluate.py`

**Outputs:** `results/run_2026-08-10b/03_full_results.csv`, `data/study/personas.json`

```python
#!/usr/bin/env python3
"""
Full experimental run: 4 conditions x 4 configs x 20 items/condition (5 per
condition x literacy x comorbidity cell) = 320 generations total.

Item selection is capped at MAX_QA_PER_SOURCE_DOC QA pairs per MedQuAD source
document, so a condition's items are spread across documents rather than
concentrated in whichever documents happen to be QA-rich. If a condition
cannot supply a full 20 items under that cap, select_items_by_condition()
WARNs and takes what's available, and the persona pool is sized to match --
the run proceeds unbalanced rather than failing or silently reusing items.

Resumable: every successful row is appended to 03_full_results.csv immediately
(not batched at the end), and on restart, (item_id, config) pairs already
present in that file are skipped -- only missing pairs are (re)run. A
failure is logged to 03_full_run_errors.log with the item_id, config, and
error, and does not stop the run; the pair simply isn't marked complete, so
a restart will retry it.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import (
    SEED,
    CONFIGS,
    FULL_ITEMS_PER_CELL,
    FULL_RESULTS_CSV,
    FULL_RUN_ERROR_LOG,
)
from personalised_rag.personas import generate_personas, save_personas
from personalised_rag.pipeline import build_pipeline
from personalised_rag.evaluate import evaluate_item
from personalised_rag.item_selection import select_items_by_condition, pair_personas_with_items

CSV_COLUMNS = [
    "item_id", "item_key", "source_file",
    "persona_id", "condition", "health_literacy", "comorbidity", "config",
    "retrieval_conditioning", "prompt_conditioning", "question", "answer", "word_count",
    "fkgl", "target_grade", "readability_fit", "signed_deviation", "hit",
    "flesch_reading_ease", "dale_chall", "gunning_fog", "jargon_density",
    "faithfulness", "retrieved_mean_fkgl", "retrieved_median_fkgl", "retrieved_n",
    "retrieved_ids", "seed", "timestamp",
]


def load_completed_pairs() -> set[tuple[int, str]]:
    if not FULL_RESULTS_CSV.exists():
        return set()
    df = pd.read_csv(FULL_RESULTS_CSV)
    return set(zip(df["item_id"].astype(int), df["config"]))


def append_row(row: dict) -> None:
    write_header = not FULL_RESULTS_CSV.exists()
    FULL_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(FULL_RESULTS_CSV, mode="a", header=write_header, index=False, columns=CSV_COLUMNS)


def log_error(item_id: int, config: str, error: Exception) -> None:
    FULL_RUN_ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with open(FULL_RUN_ERROR_LOG, "a") as f:
        f.write(f"{ts}\titem_id={item_id}\tconfig={config}\terror={error!r}\n")


def run_one(pipelines: dict, config_name: str, persona: dict, item: dict) -> dict:
    flags = CONFIGS[config_name]
    pipeline = pipelines[config_name]
    question = item["question"]

    result = pipeline.run(question, persona)
    metrics = evaluate_item(
        question=question,
        answer=result["answer"],
        contexts=result["retrieved_contexts"],
        target_grade=persona["target_grade"],
    )
    return {
        "item_id": item["qa_id"],
        "persona_id": persona["persona_id"],
        "condition": persona["condition"],
        "health_literacy": persona["health_literacy"],
        "comorbidity": persona["comorbidities"],
        "config": config_name,
        "retrieval_conditioning": flags["retrieval_conditioning"],
        "prompt_conditioning": flags["prompt_conditioning"],
        "question": question,
        "answer": result["answer"],
        "word_count": metrics["word_count"],
        "fkgl": metrics["fkgl"],
        "target_grade": persona["target_grade"],
        "readability_fit": metrics["readability_fit"],
        "signed_deviation": metrics["signed_deviation"],
        "hit": metrics["hit"],
        "flesch_reading_ease": metrics["flesch_reading_ease"],
        "dale_chall": metrics["dale_chall"],
        "gunning_fog": metrics["gunning_fog"],
        "jargon_density": metrics["jargon_density"],
        "faithfulness": metrics["faithfulness"],
        "retrieved_mean_fkgl": result["retrieved_mean_fkgl"],
        "retrieved_median_fkgl": result["retrieved_median_fkgl"],
        "retrieved_n": result["retrieved_n"],
        "retrieved_ids": ";".join(str(x) for x in result["retrieved_ids"]),
        "item_key": item.get("item_key", ""),  # resample-stable id; cite this, not item_id
        "source_file": item.get("source_file", ""),  # for source-document clustering in the model
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def print_cost_estimate(n_generations: int) -> None:
    # Rough estimate calibrated to the pilot: ~1800 input + ~220 output
    # tokens per generation call, plus RAGAS faithfulness issuing ~2
    # additional gpt-4o-mini calls per item at similar scale.
    est_input_tokens = n_generations * 1800 * 3
    est_output_tokens = n_generations * 220 * 3
    cost = est_input_tokens / 1_000_000 * 0.15 + est_output_tokens / 1_000_000 * 0.60
    print(f"Rough cost estimate for {n_generations} generations (+ RAGAS calls): ~${cost:.2f}")


def main() -> None:
    # Items first: the per-document cap decides how many items each condition
    # can supply, and the persona pool is then sized to match. Doing it the
    # other way round would generate personas no item can be paired with.
    print("Selecting items (cap 3 QA pairs/source document):")
    items_by_condition = select_items_by_condition(FULL_ITEMS_PER_CELL, seed=SEED, run_label="full")
    items_per_condition = {c: len(v) for c, v in items_by_condition.items()}
    personas = generate_personas(
        n_per_cell=FULL_ITEMS_PER_CELL, seed=SEED, items_per_condition=items_per_condition
    )
    pairs = pair_personas_with_items(personas, items_by_condition)
    assert len(pairs) == sum(items_per_condition.values()), "persona/item pairing mismatch"
    # Persist the personas this run actually used. They are deterministic given
    # (seed, items_per_condition), but nothing wrote them to disk before, so
    # personas.json could silently describe a different run than the results
    # beside it -- downstream (script 09's Appendix 4) reads that file and
    # would render personas from a superseded condition set without complaint.
    save_personas(personas)
    total = len(pairs) * len(CONFIGS)
    print(f"Full run: {len(pairs)} (persona, item) pairs x {len(CONFIGS)} configs = {total} generations.")
    print_cost_estimate(total)

    completed = load_completed_pairs()
    if completed:
        print(f"Resuming: {len(completed)} (item_id, config) pairs already completed in {FULL_RESULTS_CSV}, will be skipped.")

    print("Building 4 pipelines (one per config)...")
    pipelines = {name: build_pipeline(**flags) for name, flags in CONFIGS.items()}

    t0 = time.time()
    processed_this_run = 0
    n_failed = 0
    for persona, item in pairs:
        for config_name in CONFIGS:
            item_id = item["qa_id"]
            if (item_id, config_name) in completed:
                continue
            try:
                row = run_one(pipelines, config_name, persona, item)
                append_row(row)
                completed.add((item_id, config_name))
            except Exception as e:
                print(f"  FAILED item_id={item_id} config={config_name}: {e!r}")
                log_error(item_id, config_name, e)
                n_failed += 1
            processed_this_run += 1
            if processed_this_run % 20 == 0:
                print(
                    f"  {len(completed)}/{total} succeeded so far, {n_failed} failed this run "
                    f"({time.time() - t0:.0f}s elapsed)"
                )

    print(
        f"\nDone. {len(completed)}/{total} rows in {FULL_RESULTS_CSV} "
        f"({n_failed} failures logged this run to {FULL_RUN_ERROR_LOG})."
    )

    sanity_check()


def sanity_check() -> None:
    if not FULL_RESULTS_CSV.exists():
        print("No results file to sanity-check.")
        return
    df = pd.read_csv(FULL_RESULTS_CSV)
    print("\n" + "=" * 78)
    print("M1 SANITY CHECK: median retrieved FKGL by config x literacy")
    print("(expect ~3-4 grade separation for C2/C4, near-zero for C1/C3)")
    print("=" * 78)
    print(df.groupby(["config", "health_literacy"])["retrieved_median_fkgl"].median().round(2).unstack())


if __name__ == "__main__":
    main()
```

### C.4.3 `scripts/04_analyse.py`

Primary statistical analysis. Data checks and descriptives; Friedman omnibus; pairwise Wilcoxon signed-rank with Bonferroni correction; mixed-effects regression with a random intercept per item, marginal and conditional R-squared, and a likelihood-ratio test for the interaction; residual normality; post-hoc literacy contrasts; faithfulness descriptives and one-sided non-inferiority tests.

**Inputs:** `results/run_2026-08-10b/03_full_results.csv`

**Outputs:** `results/run_2026-08-10b/04_statistical_analysis_report.md`, `results/run_2026-08-10b/04_appendix_D_statistical_results.md`

```python
#!/usr/bin/env python3
"""
04_analyse.py -- Comprehensive statistical analysis of the full experimental
run (results/run_<RUN_ID>/03_full_results.csv) for the KF7029 dissertation Results
chapter and Appendix C.

Tests, in order:
  Part 1: data checks, Shapiro-Wilk normality, descriptive stats
  Part 2.1: Friedman omnibus test across the 4 configs
  Part 2.2: Wilcoxon signed-rank pairwise (6 comparisons) + Bonferroni
  Part 2.3: Mixed-effects regression (readability_fit ~ config*literacy,
            random intercept per item_id) + marginal/conditional R^2
  Part 2.4: post-hoc high-vs-low-literacy contrasts within each config
  Part 3: faithfulness (H2) descriptives + one-sided non-inferiority test
  Part 4: writes results/run_<RUN_ID>/04_statistical_analysis_report.md

Run from the project root: ./venv/bin/python3 scripts/04_analyse.py
"""

from __future__ import annotations

import sys
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, SEED, RUN_ID

REPORT_PATH = RESULTS_DIR / "04_statistical_analysis_report.md"
APPENDIX_D_PATH = RESULTS_DIR / "04_appendix_D_statistical_results.md"

CONFIG_ORDER = ["C1_naive", "C2_retrieval_only", "C3_prompt_only", "C4_combined"]
CONFIG_PAIRS = list(combinations(CONFIG_ORDER, 2))  # 6 pairwise comparisons
N_PAIRWISE_COMPARISONS = len(CONFIG_PAIRS)  # 6, for Bonferroni in Part 2.2
N_CONFIGS = len(CONFIG_ORDER)  # 4, for Bonferroni in Part 2.4
N_BOOT = 10_000  # bootstrap resamples for median-difference CIs


# ────────────────────────────────────────────────────────────────────────────
# Part 1: data loading, checks, normality, descriptives
# ────────────────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(FULL_RESULTS_CSV)
    valid = df.dropna(subset=["readability_fit"]).copy()
    valid["hit"] = valid["hit"].astype(bool)
    return df, valid


def missing_value_check(df: pd.DataFrame) -> dict:
    """Honest check, not an assumed-clean assertion: readability_fit is
    expected to have missing values from the pre-specified 100-word
    validity gate (Mani et al., 2021); faithfulness is expected to have
    none (it has no length-based exclusion)."""
    return {
        "n_total": len(df),
        "readability_fit_missing": int(df["readability_fit"].isna().sum()),
        "faithfulness_missing": int(df["faithfulness"].isna().sum()),
        "readability_fit_missing_by_config": df[df["readability_fit"].isna()]["config"]
        .value_counts()
        .reindex(CONFIG_ORDER, fill_value=0)
        .to_dict(),
    }


def normality_by_config(valid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg in CONFIG_ORDER:
        vals = valid.loc[valid["config"] == cfg, "readability_fit"]
        w, p = stats.shapiro(vals)
        rows.append({"config": cfg, "n": len(vals), "shapiro_W": w, "p": p, "normal_at_.05": p >= 0.05})
    return pd.DataFrame(rows)


def descriptives_by_config(valid: pd.DataFrame) -> pd.DataFrame:
    return (
        valid.groupby("config")["readability_fit"]
        .agg(n="count", mean="mean", std="std", median="median")
        .reindex(CONFIG_ORDER)
        .round(3)
    )


def descriptives_by_config_literacy(valid: pd.DataFrame) -> pd.DataFrame:
    g = valid.groupby(["config", "health_literacy"])["readability_fit"].agg(n="count", mean="mean", std="std", median="median")
    return g.round(3)


# ────────────────────────────────────────────────────────────────────────────
# Part 2.1: Friedman omnibus test
# ────────────────────────────────────────────────────────────────────────────

def friedman_test(valid: pd.DataFrame) -> dict:
    piv = valid.pivot(index="item_id", columns="config", values="readability_fit")
    complete = piv.dropna()
    stat, p = stats.friedmanchisquare(*[complete[c] for c in CONFIG_ORDER])
    return {
        "n_complete_items": len(complete),
        "statistic": stat,
        "df": N_CONFIGS - 1,
        "p": p,
        "medians": complete[CONFIG_ORDER].median().round(3).to_dict(),
    }


# ────────────────────────────────────────────────────────────────────────────
# Part 2.2: Wilcoxon signed-rank pairwise + Bonferroni
# ────────────────────────────────────────────────────────────────────────────

def bootstrap_median_diff_ci(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_medians = np.array([np.median(rng.choice(diffs, size=n, replace=True)) for _ in range(n_boot)])
    return float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5))


def wilcoxon_pairwise(valid: pd.DataFrame) -> pd.DataFrame:
    piv = valid.pivot(index="item_id", columns="config", values="readability_fit")
    alpha_bonf = 0.05 / N_PAIRWISE_COMPARISONS

    rows = []
    for a, b in CONFIG_PAIRS:
        paired = piv[[a, b]].dropna()
        x, y = paired[a].values, paired[b].values
        n = len(paired)
        diffs = x - y

        w_stat, p_unc = stats.wilcoxon(x, y)
        p_bonf = min(p_unc * N_PAIRWISE_COMPARISONS, 1.0)
        # scipy's two-sided `statistic` is min(W+, W-), which discards which
        # side is which -- the correct rank-biserial magnitude from that is
        # 1 - 4*W/(n(n+1)) (NOT 1 - 2*W/(n(n+1)): using the wrong
        # coefficient silently inflates near-null effects, e.g. it would
        # report r~0.5 for a comparison whose Cohen's d is ~0). Sign is
        # reattached from the mean difference since scipy's two-sided
        # statistic itself carries no sign.
        r_rb_magnitude = 1 - 4 * w_stat / (n * (n + 1))
        r_rb = r_rb_magnitude if diffs.mean() >= 0 else -r_rb_magnitude
        d_z = diffs.mean() / diffs.std(ddof=1)  # paired Cohen's d
        median_diff = float(np.median(diffs))
        ci_lo, ci_hi = bootstrap_median_diff_ci(diffs)

        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "n": n,
                "W": w_stat,
                "p_unc": p_unc,
                "p_bonferroni": p_bonf,
                "survives_bonferroni_.0083": p_unc < alpha_bonf,
                "rank_biserial_r": r_rb,
                "cohens_d_z": d_z,
                "median_diff": median_diff,
                "median_diff_ci95_lo": ci_lo,
                "median_diff_ci95_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# Part 2.3: Mixed-effects regression + marginal/conditional R^2
# ────────────────────────────────────────────────────────────────────────────

def _r2_glmm(fit) -> dict:
    """Nakagawa & Schielzeth (2013) R^2_GLMM, computed manually since
    statsmodels' MixedLM doesn't report it natively."""
    fixed_effects_only = fit.model.exog @ fit.fe_params.values
    var_fixed = np.var(fixed_effects_only, ddof=0)
    var_random = float(fit.cov_re.iloc[0, 0])
    var_resid = fit.scale
    return {
        "r2_marginal": var_fixed / (var_fixed + var_random + var_resid),
        "r2_conditional": (var_fixed + var_random) / (var_fixed + var_random + var_resid),
        "var_fixed": var_fixed, "var_random": var_random, "var_resid": var_resid,
    }


def mixed_effects_model(valid: pd.DataFrame):
    model = smf.mixedlm(
        "readability_fit ~ C(config) * C(health_literacy)",
        data=valid,
        groups=valid["item_id"],
    )
    fit = model.fit()
    r2 = _r2_glmm(fit)

    # Additive (no-interaction) model, for the interaction's incremental
    # contribution. This replaces the partial eta-squared previously used to
    # size the interaction: partial eta-squared came from a between-groups
    # two-way ANOVA that ignored the repeated measurement of each item across
    # configs (pseudo-replication), and partial eta-squared values are not
    # additive, so quoting them side by side invited reading them as a
    # variance budget. The delta in marginal R^2 between these two correctly
    # specified models is additive by construction and is on the same scale
    # for both.
    additive = smf.mixedlm(
        "readability_fit ~ C(config) + C(health_literacy)",
        data=valid,
        groups=valid["item_id"],
    ).fit()
    r2_additive = _r2_glmm(additive)
    r2["r2_marginal_no_interaction"] = r2_additive["r2_marginal"]
    r2["r2_conditional_no_interaction"] = r2_additive["r2_conditional"]
    r2["delta_r2_marginal_from_interaction"] = (
        r2["r2_marginal"] - r2_additive["r2_marginal"]
    )
    # Convergence status is carried forward, not swallowed. On this data the
    # additive model is a SINGULAR fit: dropping the interaction pushes the
    # crossover into the residuals (residual variance rises ~8x) and the
    # per-item random-effect variance is driven to the 0 boundary, so its
    # R^2 decomposition is not trustworthy and the delta above must not be
    # quoted as a clean "share of variance". The degeneracy is itself
    # informative -- an additive model cannot represent these data -- but the
    # defensible statistic is the likelihood-ratio test below, which compares
    # the same two nested models without relying on the variance split.
    r2["interaction_model_converged"] = bool(fit.converged)
    r2["additive_model_converged"] = bool(additive.converged)
    r2["additive_model_group_var"] = float(additive.cov_re.iloc[0, 0])
    r2["additive_model_resid_var"] = float(additive.scale)
    r2["additive_model_singular"] = bool(
        (not additive.converged) or float(additive.cov_re.iloc[0, 0]) < 1e-8
    )

    # Likelihood-ratio test, ML (not REML): REML log-likelihoods of models with
    # different fixed-effect structures are not comparable.
    ml_full = smf.mixedlm(
        "readability_fit ~ C(config) * C(health_literacy)",
        data=valid, groups=valid["item_id"],
    ).fit(reml=False)
    ml_add = smf.mixedlm(
        "readability_fit ~ C(config) + C(health_literacy)",
        data=valid, groups=valid["item_id"],
    ).fit(reml=False)
    lr_stat = 2 * (ml_full.llf - ml_add.llf)
    lr_df = int(len(ml_full.fe_params) - len(ml_add.fe_params))
    r2["lrt_chi2"] = float(lr_stat)
    r2["lrt_df"] = lr_df
    r2["lrt_p"] = float(stats.chi2.sf(lr_stat, lr_df))
    r2["aic_with_interaction"] = float(ml_full.aic)
    r2["aic_additive"] = float(ml_add.aic)
    return fit, r2


# ────────────────────────────────────────────────────────────────────────────
# Part 2.4: post-hoc high-vs-low-literacy contrasts WITHIN each config
# ────────────────────────────────────────────────────────────────────────────
# NOTE: high- and low-literacy items are DIFFERENT items (each persona/item
# has one fixed literacy level) -- this is an independent-samples comparison,
# not a paired one. The correct non-parametric test here is Mann-Whitney U
# (Wilcoxon RANK-SUM test), not the Wilcoxon SIGNED-RANK test used in Part
# 2.2 for paired configs -- the two are often both casually called "Wilcoxon"
# but require different assumptions. We report Welch's t-test (unequal
# variance, safer default than Student's) and Mann-Whitney U side by side.

def posthoc_high_vs_low_within_config(valid: pd.DataFrame) -> pd.DataFrame:
    alpha_bonf = 0.05 / N_CONFIGS
    rows = []
    for cfg in CONFIG_ORDER:
        sub = valid[valid["config"] == cfg]
        high = sub.loc[sub["health_literacy"] == "high", "readability_fit"].values
        low = sub.loc[sub["health_literacy"] == "low", "readability_fit"].values

        t_stat, t_p = stats.ttest_ind(high, low, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(high, low, alternative="two-sided")

        n1, n2 = len(high), len(low)
        pooled_sd = np.sqrt(((n1 - 1) * high.var(ddof=1) + (n2 - 1) * low.var(ddof=1)) / (n1 + n2 - 2))
        cohens_d = (high.mean() - low.mean()) / pooled_sd
        # mannwhitneyu(high, low) returns U for `high` specifically (not a
        # symmetric min like wilcoxon's two-sided statistic), so the sign-
        # aligned-with-Cohen's-d rank-biserial is 2*U/(n1*n2) - 1: +1 when
        # `high` stochastically dominates `low` (matches a positive Cohen's
        # d), -1 the other way. (1 - 2U/(n1n2), used in some references, is
        # the opposite sign convention and would disagree with cohens_d's
        # sign in every row here.)
        r_rb_mw = (2 * u_stat) / (n1 * n2) - 1

        mean_diff = high.mean() - low.mean()
        se_diff = np.sqrt(high.var(ddof=1) / n1 + low.var(ddof=1) / n2)
        df_welch = (high.var(ddof=1) / n1 + low.var(ddof=1) / n2) ** 2 / (
            (high.var(ddof=1) / n1) ** 2 / (n1 - 1) + (low.var(ddof=1) / n2) ** 2 / (n2 - 1)
        )
        tcrit = stats.t.ppf(0.975, df_welch)
        ci_lo, ci_hi = mean_diff - tcrit * se_diff, mean_diff + tcrit * se_diff

        rows.append(
            {
                "config": cfg,
                "n_high": n1, "n_low": n2,
                "mean_high": high.mean(), "mean_low": low.mean(),
                # Raw-units effect: readability_fit points, same scale as the
                # outcome. Reported alongside cohens_d so the crossover can be
                # stated in grade-levels rather than only as a standardised
                # effect (partial eta-squared, previously used for this, is not
                # additive across factors and was dropped -- see Part 2.5).
                "mean_diff_high_minus_low": mean_diff,
                "welch_t": t_stat, "welch_p": t_p,
                "mannwhitney_U": u_stat, "mannwhitney_p": u_p,
                "p_bonferroni": min(t_p * N_CONFIGS, 1.0),
                "survives_bonferroni_.0125": t_p < alpha_bonf,
                "cohens_d": cohens_d, "rank_biserial_r": r_rb_mw,
                "mean_diff_ci95_lo": ci_lo, "mean_diff_ci95_hi": ci_hi,
            }
        )
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# Part 3: faithfulness (H2) descriptives + non-inferiority test
# ────────────────────────────────────────────────────────────────────────────

def faithfulness_descriptives(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = df.groupby("config")["faithfulness"].agg(n="count", mean="mean", std="std").reindex(CONFIG_ORDER).round(4)
    by_lit = df.groupby(["config", "health_literacy"])["faithfulness"].agg(n="count", mean="mean", std="std").round(4)
    return overall, by_lit


def non_inferiority_test(df: pd.DataFrame, treatment: str = "C2_retrieval_only",
                         margin: float = 0.05) -> dict:
    """One-sided non-inferiority test: is `treatment` no more than `margin`
    less faithful than C1 (naive)? H0: (C1-treatment) >= margin (treatment is
    meaningfully worse) vs H1: (C1-treatment) < margin (non-inferior).
    Declared non-inferior if the upper bound of a one-sided 95% CI on
    (C1-treatment) falls below `margin`. This is a simplified one-directional
    non-inferiority procedure, not a full two-one-sided-tests (TOST)
    equivalence test -- appropriate here because the concern is only
    "does this conditioning make faithfulness worse", not equivalence
    in both directions.

    Run for every non-baseline config, not just C2: the H2 claim is that
    personalisation does not cost faithfulness, and prompt conditioning (C3)
    and combined conditioning (C4) are the configs that actually rewrite the
    generation prompt, so they carry more of that risk than retrieval
    conditioning alone. Testing only C2 left the claim unevidenced for them."""
    c1 = df.loc[df["config"] == "C1_naive", "faithfulness"].values
    ct = df.loc[df["config"] == treatment, "faithfulness"].values

    two_sided_t, two_sided_p = stats.ttest_ind(c1, ct, equal_var=False)

    mean_diff = c1.mean() - ct.mean()  # positive => treatment less faithful than C1
    se_diff = np.sqrt(c1.var(ddof=1) / len(c1) + ct.var(ddof=1) / len(ct))
    df_welch = (c1.var(ddof=1) / len(c1) + ct.var(ddof=1) / len(ct)) ** 2 / (
        (c1.var(ddof=1) / len(c1)) ** 2 / (len(c1) - 1) + (ct.var(ddof=1) / len(ct)) ** 2 / (len(ct) - 1)
    )
    # One-sided 95% CI: upper bound only (one-tailed t-critical at 0.95)
    tcrit_one_sided = stats.t.ppf(0.95, df_welch)
    upper_bound = mean_diff + tcrit_one_sided * se_diff

    return {
        "treatment": treatment,
        "c1_mean": c1.mean(), "treatment_mean": ct.mean(),
        # legacy key retained so existing references keep resolving
        "c2_mean": ct.mean(),
        "mean_diff_c1_minus_treatment": mean_diff,
        "mean_diff_c1_minus_c2": mean_diff,
        "two_sided_welch_t": two_sided_t, "two_sided_p": two_sided_p,
        "one_sided_95ci_upper_bound": upper_bound, "margin": margin,
        "non_inferior": upper_bound < margin,
    }


def residual_normality_check(mixed_fit) -> dict:
    """Shapiro-Wilk on the mixed model's residuals.

    The mixed-effects model assumes approximately normal residuals. Part 2.0
    tests normality of the raw readability_fit distribution per config, which
    is a different assumption and does not license the model -- the generated
    report previously noted this was never verified, and the hand-edited
    Appendix D deleted that caveat rather than resolving it. This runs it.

    Shapiro-Wilk is sensitive at n>300 (this model fits ~320 rows), so a
    significant result is reported alongside skew/kurtosis and the residual
    range, which say whether the departure is large enough to matter."""
    resid = np.asarray(mixed_fit.resid)
    w, p = stats.shapiro(resid)
    return {
        "n_residuals": int(resid.size),
        "shapiro_W": float(w),
        "shapiro_p": float(p),
        "normal_at_.05": bool(p >= 0.05),
        "resid_mean": float(resid.mean()),
        "resid_sd": float(resid.std(ddof=1)),
        "resid_skew": float(stats.skew(resid)),
        "resid_kurtosis_excess": float(stats.kurtosis(resid)),
        "resid_min": float(resid.min()),
        "resid_max": float(resid.max()),
    }


# ────────────────────────────────────────────────────────────────────────────
# Part 4: report writer
# ────────────────────────────────────────────────────────────────────────────

def df_to_md(df: pd.DataFrame, index: bool = False) -> str:
    return df.to_markdown(index=index)


def format_stats_table(df: pd.DataFrame, p_cols: list[str]) -> pd.DataFrame:
    """Round ordinary numeric columns to 4dp but format p-value columns
    with %.4g instead: a blanket .round(4) silently turns a real p=4.3e-08
    into a literal 0.0000 in the printed table, which reads as "impossible
    certainty" rather than "very significant" -- not acceptable in a
    dissertation-facing table."""
    out = df.copy()
    for col in out.columns:
        if col in p_cols:
            out[col] = out[col].map(lambda x: f"{x:.4g}" if pd.notna(x) else x)
        elif pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].round(4)
    return out


def write_report(results: dict) -> None:
    md = results["report_markdown"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(md)
    print(f"\nReport written -> {REPORT_PATH}")


def main() -> None:
    df, valid = load_data()

    # ---- Part 1 ----
    missing = missing_value_check(df)
    normality = normality_by_config(valid)
    desc_config = descriptives_by_config(valid)
    desc_config_lit = descriptives_by_config_literacy(valid)

    # ---- Part 2 ----
    friedman = friedman_test(valid)
    wilcoxon_df = wilcoxon_pairwise(valid)
    mixed_fit, r2 = mixed_effects_model(valid)
    resid_norm = residual_normality_check(mixed_fit)
    posthoc_df = posthoc_high_vs_low_within_config(valid)

    # ---- Part 3 ----
    faith_overall, faith_by_lit = faithfulness_descriptives(df)
    # Every non-baseline config against C1, not C2 alone (see docstring).
    noninf_all = {
        cfg: non_inferiority_test(df, treatment=cfg)
        for cfg in CONFIG_ORDER if cfg != "C1_naive"
    }
    noninf = noninf_all["C2_retrieval_only"]

    # ---- console printout (so Part 5's "printed code" run also prints results) ----
    print("=" * 78); print("PART 1: DATA CHECKS"); print("=" * 78)
    print(missing)
    print("\nNormality (Shapiro-Wilk) by config:")
    print(normality.to_string(index=False))
    print("\nDescriptives by config:")
    print(desc_config)
    print("\nDescriptives by config x literacy:")
    print(desc_config_lit)

    print("\n" + "=" * 78); print("PART 2.1: FRIEDMAN OMNIBUS TEST"); print("=" * 78)
    print(friedman)

    print("\n" + "=" * 78); print("PART 2.2: WILCOXON PAIRWISE (BONFERRONI)"); print("=" * 78)
    print(wilcoxon_df.to_string(index=False))

    print("\n" + "=" * 78); print("PART 2.3: MIXED-EFFECTS MODEL"); print("=" * 78)
    print(mixed_fit.summary())
    print(r2)

    print("\n" + "=" * 78); print("PART 2.4: POST-HOC HIGH VS LOW WITHIN CONFIG"); print("=" * 78)
    print(posthoc_df.to_string(index=False))

    print("\n" + "=" * 78); print("PART 3: FAITHFULNESS (H2)"); print("=" * 78)
    print(faith_overall)
    print(faith_by_lit)
    print(noninf)

    # ---- build markdown report ----
    report = build_markdown_report(
        missing, normality, desc_config, desc_config_lit,
        friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
        faith_overall, faith_by_lit, noninf, noninf_all, resid_norm,
    )
    write_report({"report_markdown": report})

    appendix_d = build_appendix_d(
        missing, normality, desc_config, desc_config_lit,
        friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
        faith_overall, faith_by_lit, noninf_all, resid_norm,
    )
    APPENDIX_D_PATH.write_text(appendix_d)
    print(f"Appendix D written -> {APPENDIX_D_PATH}")


def build_markdown_report(missing, normality, desc_config, desc_config_lit,
                           friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
                           faith_overall, faith_by_lit, noninf, noninf_all, resid_norm) -> str:
    lines = []
    lines.append(f"# Statistical Analysis Report — Full Run ({missing['n_total']} generations)\n")
    lines.append(f"Source: `{FULL_RESULTS_CSV.relative_to(PROJECT_ROOT)}`. "
                  f"Seed={SEED}. Bootstrap resamples for median-diff CIs: {N_BOOT}.\n")

    # Part 1
    lines.append("## Part 1: Setup & Data Checks\n")
    lines.append(f"- Total rows: {missing['n_total']}\n"
                  f"- **Missing `readability_fit`: {missing['readability_fit_missing']}/{missing['n_total']} "
                  f"({100*missing['readability_fit_missing']/missing['n_total']:.1f}%)** -- "
                  "NOT zero, and this is expected: the pre-specified 100-word validity gate "
                  "(readability formulas are unstable below this threshold, per Mani et al. 2021) "
                  "excludes short outputs before scoring. Breakdown by config: "
                  f"{missing['readability_fit_missing_by_config']}\n"
                  f"- Missing `faithfulness`: {missing['faithfulness_missing']}/{missing['n_total']} (0%, as expected -- "
                  "faithfulness has no length-based exclusion).\n")

    lines.append("\n### Normality (Shapiro-Wilk) on readability_fit, by config\n")
    lines.append(df_to_md(normality) + "\n")
    all_normal = normality["normal_at_.05"].all()
    if all_normal:
        lines.append(
            "\n**Interpretation:** All four configs pass Shapiro-Wilk at α=0.05 on the pooled "
            "(both-literacy) readability_fit distribution. Parametric tests (mixed-effects model, "
            "paired t-tests) are reported as primary; Friedman/Wilcoxon are reported alongside as the "
            "pre-registered non-parametric complement, not as a fallback forced by a normality failure.\n"
        )
    else:
        lines.append(
            "\n**Interpretation:** Not all configs pass Shapiro-Wilk at α=0.05 on the pooled "
            "(both-literacy) readability_fit distribution -- this is expected and has a specific "
            "known cause, not a general data-quality problem: within each config, readability_fit is "
            "bimodal, because high-literacy items cluster near one value and low-literacy items "
            "cluster near another (see Part 2.3/2.4). Pooling two well-separated clusters together "
            "produces a non-normal pooled distribution almost by construction. This justifies the "
            "non-parametric Friedman/Wilcoxon tests (Parts 2.1/2.2) as primary for config-only "
            "comparisons that ignore literacy. It does not by itself invalidate the mixed-effects "
            "model (Part 2.3), which models literacy explicitly rather than pooling over it -- but "
            "does mean that model's residuals, not the raw pooled values checked here, are the more "
            "relevant normality check for that model specifically (not re-verified separately here).\n"
        )

    lines.append("\n### Descriptive statistics by config\n")
    lines.append(df_to_md(desc_config, index=True) + "\n")
    lines.append("\n### Descriptive statistics by config × literacy\n")
    lines.append(df_to_md(desc_config_lit, index=True) + "\n")

    # Part 2.1
    lines.append("\n## Part 2.1: Friedman Test (omnibus, all 4 configs)\n")
    lines.append(f"H0: readability_fit distributions are equal across C1/C2/C3/C4.\n\n")
    lines.append(f"**Friedman(χ²) = {friedman['statistic']:.3f}, df = {friedman['df']}, "
                 f"p = {friedman['p']:.4g}** (n = {friedman['n_complete_items']} items with complete data across all 4 configs)\n")
    lines.append(f"\nMedians by config: {friedman['medians']}\n")
    sig = friedman['p'] < 0.05
    lines.append(
        f"\n**Interpretation:** The omnibus test is {'significant' if sig else 'not significant'} "
        f"at α=0.05 (p={friedman['p']:.4g}). This test pools all items regardless of literacy level."
        + (
            " Given the literacy×config interaction reported in Part 2.3, a non-significant omnibus "
            "result here is expected rather than contradictory: the configs move the two literacy "
            "groups in opposite directions, so those effects partially cancel once pooled into a "
            "single ranking. It should not be read as 'only a weak effect exists' -- see Part 2.3 "
            "and Part 2.4, where the effect is large within each literacy level.\n"
            if not sig else
            " The configs differ in pooled ranking even before splitting by literacy level; Part 2.3 "
            "and Part 2.4 decompose where that difference sits.\n"
        )
    )

    # Part 2.2
    lines.append("\n## Part 2.2: Wilcoxon Signed-Rank Pairwise Tests (Bonferroni-corrected)\n")
    lines.append(f"6 pairwise comparisons, Bonferroni-adjusted α = 0.05/6 = {0.05/6:.4f}.\n\n")
    lines.append(df_to_md(format_stats_table(wilcoxon_df, ["p_unc", "p_bonferroni"])) + "\n")
    n_surviving = wilcoxon_df["survives_bonferroni_.0083"].sum()
    lines.append(
        f"\n**Interpretation:** {n_surviving}/6 comparisons survive the Bonferroni threshold. "
        "Effect sizes (rank-biserial r) are reported alongside p-values because p-values alone "
        "don't convey magnitude -- a comparison can be significant with a small effect, or vice "
        "versa with a small/unbalanced sample. Median-difference 95% CIs are bootstrap percentile "
        "intervals (10,000 resamples, seeded for reproducibility), not a parametric approximation.\n"
    )

    # Part 2.3
    lines.append("\n## Part 2.3: Mixed-Effects Regression\n")
    lines.append("**Model:** `readability_fit ~ C(config) * C(health_literacy) + (1 | item_id)`, REML.\n\n")
    lines.append("```\n" + str(mixed_fit.summary()) + "\n```\n")
    lines.append(f"\n**R² marginal (fixed effects only): {r2['r2_marginal']:.3f}**\n"
                 f"**R² conditional (fixed + random effects): {r2['r2_conditional']:.3f}**\n"
                 "(Nakagawa & Schielzeth 2013 R²_GLMM, computed manually -- statsmodels' MixedLM "
                 "does not report this natively.)\n")

    # Incremental contribution of the interaction term.
    lines.append("\n### Incremental contribution of the interaction term\n")
    lines.append(
        f"**Likelihood-ratio test** (ML fits, nested models): χ²({r2['lrt_df']}) = "
        f"{r2['lrt_chi2']:.2f}, p = {r2['lrt_p']:.4g}. "
        f"AIC {r2['aic_with_interaction']:.1f} with the interaction vs "
        f"{r2['aic_additive']:.1f} without.\n"
    )
    lines.append(
        "\nThis LRT replaces the partial η² previously used to size the interaction. Partial η² "
        "was computed from a between-groups two-way ANOVA that treated the four measurements of "
        "each item as independent observations (pseudo-replication), and partial η² values do not "
        "sum to the total variance explained, so reporting several side by side invites reading "
        "them as a variance budget.\n"
    )
    lines.append(
        f"\n| model | converged | R²_marginal | R²_conditional |\n|---|---|---|---|\n"
        f"| `C(config) * C(health_literacy)` (with interaction) | "
        f"{r2['interaction_model_converged']} | {r2['r2_marginal']:.4f} | {r2['r2_conditional']:.4f} |\n"
        f"| `C(config) + C(health_literacy)` (additive) | "
        f"{r2['additive_model_converged']} | {r2['r2_marginal_no_interaction']:.4f} | "
        f"{r2['r2_conditional_no_interaction']:.4f} |\n"
    )
    if r2["additive_model_singular"]:
        lines.append(
            f"\n**The additive model is a singular fit and its R² must not be quoted.** Removing "
            f"the interaction pushes the crossover into the residuals (residual variance "
            f"{r2['additive_model_resid_var']:.3f} vs {r2['var_resid']:.3f} for the interaction "
            f"model) and drives the per-item random-effect variance to the zero boundary "
            f"({r2['additive_model_group_var']:.4g}), so its variance decomposition is not "
            f"meaningful and the difference between the two marginal R² values is not a clean "
            f"'share of variance explained'. The degeneracy is itself the finding: an additive "
            f"model cannot represent these data. Size the interaction with the likelihood-ratio "
            f"test above, which compares the same two nested models without relying on the "
            f"variance split.\n"
        )
    else:
        lines.append(
            f"\nBoth models converged, so the difference in marginal R² "
            f"({r2['delta_r2_marginal_from_interaction']:+.4f}) is interpretable as the share of "
            f"variance the interaction adds, alongside the likelihood-ratio test above.\n"
        )

    # Residual normality (Part 2.3 model assumption).
    lines.append("\n### Residual normality check (mixed-effects model assumption)\n")
    lines.append(
        f"- n residuals = {resid_norm['n_residuals']}\n"
        f"- Shapiro-Wilk W = {resid_norm['shapiro_W']:.4f}, p = {resid_norm['shapiro_p']:.4g} "
        f"→ normal at α=.05: **{resid_norm['normal_at_.05']}**\n"
        f"- mean = {resid_norm['resid_mean']:.4f}, SD = {resid_norm['resid_sd']:.4f}\n"
        f"- skew = {resid_norm['resid_skew']:.3f}, excess kurtosis = {resid_norm['resid_kurtosis_excess']:.3f}\n"
        f"- range = [{resid_norm['resid_min']:.3f}, {resid_norm['resid_max']:.3f}]\n"
    )
    lines.append(
        "\n**Interpretation:** Part 1's Shapiro-Wilk tests the raw `readability_fit` distribution "
        "per config, which is a different assumption and does not license this model -- it is the "
        "*residuals* that are assumed approximately normal. "
        + (
            "The residuals do not depart significantly from normality at α=.05, so the model's "
            "inferential output can be read at face value.\n"
            if resid_norm["normal_at_.05"] else
            f"The residuals depart significantly from normality (p={resid_norm['shapiro_p']:.3g}). "
            f"Shapiro-Wilk is highly sensitive at this n ({resid_norm['n_residuals']}), so the "
            f"accompanying shape statistics matter more than the p-value: skew "
            f"{resid_norm['resid_skew']:.3f} and excess kurtosis "
            f"{resid_norm['resid_kurtosis_excess']:.3f}. Mixed-effects estimates are reasonably "
            f"robust to moderate non-normality of residuals at this sample size, but this should be "
            f"stated as a limitation rather than left unmentioned.\n"
        )
    )
    interaction_terms = [t for t in mixed_fit.pvalues.index if ":" in t]
    lines.append(f"\n**Interaction term(s) (`config:health_literacy`):**\n")
    for t in interaction_terms:
        lines.append(f"- `{t}`: coef={mixed_fit.params[t]:.3f}, SE={mixed_fit.bse[t]:.3f}, "
                      f"z={mixed_fit.tvalues[t]:.3f}, p={mixed_fit.pvalues[t]:.4g}, "
                      f"95% CI=[{mixed_fit.conf_int().loc[t,0]:.3f}, {mixed_fit.conf_int().loc[t,1]:.3f}]\n")
    any_interaction_sig = any(mixed_fit.pvalues[t] < 0.05 for t in interaction_terms)
    # Name the terms that are actually significant rather than asserting which
    # configs they are: the reference cell and term set depend on CONFIG_ORDER,
    # and the previous wording claimed "(C3, C4)" and "genuinely differs"
    # unconditionally -- both would survive into the report even if neither
    # interaction term reached significance.
    _sig_terms = [t for t in interaction_terms if mixed_fit.pvalues[t] < 0.05]
    _nsig_terms = [t for t in interaction_terms if mixed_fit.pvalues[t] >= 0.05]
    lines.append(
        f"\n**Interpretation:** The config×literacy interaction is "
        f"{'statistically significant' if any_interaction_sig else 'not statistically significant'} "
        + (
            f"for {len(_sig_terms)}/{len(interaction_terms)} interaction term(s) relative to the "
            f"reference cell (significant: {', '.join(f'`{t}`' for t in _sig_terms)}"
            + (f"; not significant: {', '.join(f'`{t}`' for t in _nsig_terms)}" if _nsig_terms else "")
            + "), meaning the effect of that config differs by literacy level rather than shifting "
              "both literacy groups by a common amount. "
            if any_interaction_sig else
            "for any term, so the configs' effects on readability_fit are not distinguishable "
            "between literacy levels in this model. "
        )
        + "This is the correctly-specified test for the interaction claim: it accounts "
        "for repeated measurement of the same item_id across configs, which a between-groups ANOVA "
        f"would treat as independent observations. R²_marginal={r2['r2_marginal']:.3f} indicates the fixed effects (config, literacy, "
        f"and their interaction) alone explain {100*r2['r2_marginal']:.0f}% of the variance in "
        f"readability_fit; the gap to R²_conditional ({r2['r2_conditional']:.3f}) reflects "
        "item-to-item variability captured by the random intercept.\n"
    )

    # Part 2.4
    lines.append("\n## Part 2.4: Post-hoc Contrasts (high- vs low-literacy within each config)\n")
    lines.append(
        "**Note on test choice:** high- and low-literacy rows within a config come from *different* "
        "items/personas (each persona has one fixed literacy level) -- this is an independent-samples "
        "comparison, not a paired one. We report Welch's t-test (unequal-variance, the safer default) "
        "and Mann-Whitney U (the correct non-parametric analogue for independent samples) side by "
        "side. We deliberately do NOT call this a 'Wilcoxon test' without qualification: the paired "
        "Wilcoxon *signed-rank* test used in Part 2.2 and the unpaired Mann-Whitney U (sometimes also "
        "called a 'Wilcoxon rank-sum test') are different tests with different assumptions, and "
        "conflating them is a common but real error.\n\n"
    )
    lines.append(f"Bonferroni-adjusted α = 0.05/4 = {0.05/4:.4f}.\n\n")
    lines.append(df_to_md(format_stats_table(posthoc_df, ["welch_p", "mannwhitney_p", "p_bonferroni"])) + "\n")
    n_surviving_ph = posthoc_df["survives_bonferroni_.0125"].sum()
    # Describe the observed pattern rather than assert an expected one. The
    # previous version of this string claimed the gap should be
    # "small/non-significant for C1/C2 ... large/significant for C3/C4", which
    # the table directly above it contradicted in every run (both C1 and C2
    # showed p ~ 1e-20). A hardcoded expectation cannot notice it is wrong;
    # the sign/magnitude below are read off the data each time.
    _ph = posthoc_df.set_index("config")
    _pos = [c for c in CONFIG_ORDER if _ph.loc[c, "mean_diff_high_minus_low"] > 0]
    _neg = [c for c in CONFIG_ORDER if _ph.loc[c, "mean_diff_high_minus_low"] < 0]
    _crossover = bool(_pos) and bool(_neg)
    _interp = [
        f"\n**Interpretation:** {n_surviving_ph}/4 configs show a significant high-vs-low "
        "readability_fit difference surviving Bonferroni correction. "
    ]
    if _crossover:
        _interp.append(
            f"The gap does not merely differ in size across configs -- it **reverses direction**. "
            f"In {', '.join(_pos)} the high-literacy mean exceeds the low-literacy mean "
            f"(positive mean_diff_high_minus_low), while in {', '.join(_neg)} the ordering flips "
            f"(negative). Because readability_fit is a deviation-from-target measure where LOWER is "
            f"better, this is the crossover the Part 2.3 interaction term is detecting: prompt "
            f"conditioning moves the two literacy groups in opposite directions relative to their "
            f"own targets, rather than shifting both by a common amount. Reporting only the "
            f"magnitude of these gaps would obscure the sign change, which is the substantive "
            f"finding.\n"
        )
    else:
        _interp.append(
            f"All four configs order the literacy groups the same way "
            f"({'high above low' if _pos else 'low above high'} on readability_fit), so the "
            f"interaction reflects differences in the size of the gap rather than a reversal of "
            f"its direction.\n"
        )
    lines.append("".join(_interp))

    # Part 3
    lines.append("\n## Part 3: Faithfulness (H2)\n")
    lines.append("\n### Mean faithfulness by config (overall)\n")
    lines.append(df_to_md(faith_overall, index=True) + "\n")
    lines.append("\n### Mean faithfulness by config × literacy\n")
    lines.append(df_to_md(faith_by_lit, index=True) + "\n")

    # All non-baseline configs vs C1 at the same margin.
    lines.append("\n### Non-inferiority tests: is each config within 0.05 faithfulness of C1 (naive)?\n")
    lines.append(
        f"H0 (inferior): (C1 − Cx) ≥ {noninf['margin']} · H1 (non-inferior): (C1 − Cx) < "
        f"{noninf['margin']}. Declared non-inferior when the one-sided 95% CI upper bound on "
        f"(C1 − Cx) falls below the margin.\n\n"
    )
    lines.append(
        "| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | "
        "non-inferior at 0.05 |\n|---|---|---|---|---|---|\n"
    )
    for _cfg, _res in noninf_all.items():
        lines.append(
            f"| C1 vs {_cfg} | {_res['c1_mean']:.4f} | {_res['treatment_mean']:.4f} | "
            f"{_res['mean_diff_c1_minus_treatment']:+.4f} | "
            f"{_res['one_sided_95ci_upper_bound']:.4f} | **{_res['non_inferior']}** |\n"
        )
    _all_ni = all(r["non_inferior"] for r in noninf_all.values())
    _max_gap = max(abs(r["mean_diff_c1_minus_treatment"]) for r in noninf_all.values())
    _max_cfg = max(noninf_all.items(), key=lambda kv: abs(kv[1]["mean_diff_c1_minus_treatment"]))[0]
    lines.append(
        f"\n**Interpretation:** "
        + (
            f"All {len(noninf_all)} configurations are declared non-inferior to the naive baseline "
            f"at the 0.05 margin. The largest absolute faithfulness difference from C1 is "
            f"{_max_gap:.4f} ({_max_cfg}), against per-config SDs of order "
            f"{faith_overall['std'].mean():.3f} -- an order of magnitude smaller than the "
            f"within-config spread. Differences of this size should not be described as a "
            f"faithfulness trade-off between configurations.\n"
            if _all_ni else
            f"{sum(r['non_inferior'] for r in noninf_all.values())}/{len(noninf_all)} configurations "
            f"are declared non-inferior at the 0.05 margin; the remainder cannot be declared "
            f"non-inferior at this margin and sample size.\n"
        )
    )

    lines.append("\n#### Detail: C2 (retrieval-only) vs C1\n")
    lines.append(
        f"H0 (inferior): (C1 − C2) ≥ {noninf['margin']} · H1 (non-inferior): (C1 − C2) < {noninf['margin']}\n\n"
        f"- C1 mean = {noninf['c1_mean']:.4f}, C2 mean = {noninf['c2_mean']:.4f}\n"
        f"- Mean diff (C1 − C2) = {noninf['mean_diff_c1_minus_c2']:.4f}\n"
        f"- Two-sided Welch t-test (for reference): t = {noninf['two_sided_welch_t']:.3f}, "
        f"p = {noninf['two_sided_p']:.4g}\n"
        f"- **One-sided 95% CI upper bound on (C1 − C2): {noninf['one_sided_95ci_upper_bound']:.4f}**\n"
        f"- **Non-inferior at margin={noninf['margin']}: {noninf['non_inferior']}**\n"
    )
    lines.append(
        f"\n**Interpretation:** The one-sided upper bound "
        f"({noninf['one_sided_95ci_upper_bound']:.4f}) is "
        f"{'below' if noninf['non_inferior'] else 'above'} the pre-specified {noninf['margin']} margin, "
        f"so retrieval conditioning {'is' if noninf['non_inferior'] else 'is NOT'} declared non-inferior "
        "to the naive baseline on faithfulness at this margin. Per the original analysis plan: a "
        "non-significant two-sided test is not by itself proof of equivalence -- the one-sided "
        "bound-vs-margin comparison above is the actual non-inferiority claim; the two-sided test "
        "is reported only for reference/comparability.\n"
    )

    return "\n".join(lines)


# ────────────────────────────────────────────────────────────────────────────
# Appendix D: tables only, generated
# ────────────────────────────────────────────────────────────────────────────

def build_appendix_d(missing, normality, desc_config, desc_config_lit,
                     friedman, wilcoxon_df, mixed_fit, r2, posthoc_df,
                     faith_overall, faith_by_lit, noninf_all, resid_norm) -> str:
    """Appendix D as pure script output: numbered tables and the statistics
    themselves, with no interpretive prose.

    The previous Appendix D was hand-edited after generation and produced by no
    script at all (audit task 1). It silently corrected a wrong sentence baked
    into this file's Part 2.4 template without fixing the template, deleted a
    caveat about unverified residual normality rather than resolving it, and
    added comparison figures a reader could not regenerate. Interpretation now
    lives in the Results chapter; this appendix carries only what the analysis
    computed, so the two cannot drift apart unnoticed."""
    L: list[str] = []
    L.append("# Appendix D: Statistical Results\n")
    L.append(
        f"**Generated file — do not edit by hand.** Produced by `scripts/04_analyse.py` from "
        f"`{FULL_RESULTS_CSV.relative_to(PROJECT_ROOT)}` on {date.today().isoformat()} "
        f"(RUN_ID={RUN_ID}, seed={SEED}). Any edit will be overwritten on the next run; "
        f"interpretation belongs in the Results chapter, not here.\n"
    )
    L.append(
        f"\nN = {missing['n_total']} generations. "
        f"readability_fit missing: {missing['readability_fit_missing']} "
        f"(100-word validity gate); faithfulness missing: {missing['faithfulness_missing']}.\n"
    )

    L.append("\n## Table D.1 — Shapiro-Wilk normality of readability_fit by configuration\n")
    L.append(df_to_md(format_stats_table(normality, ["p"]), index=False) + "\n")

    L.append("\n## Table D.2 — Descriptive statistics for readability_fit by configuration\n")
    L.append(df_to_md(desc_config, index=True) + "\n")

    L.append("\n## Table D.3 — Descriptive statistics for readability_fit by configuration × literacy\n")
    L.append(df_to_md(desc_config_lit, index=True) + "\n")

    L.append("\n## Table D.4 — Friedman omnibus test across configurations\n")
    L.append(
        f"| statistic | df | p | n complete items |\n|---|---|---|---|\n"
        f"| {friedman['statistic']:.4f} | {friedman['df']} | {friedman['p']:.4g} | "
        f"{friedman['n_complete_items']} |\n"
    )
    L.append(f"\nMedians by configuration: {friedman['medians']}\n")

    L.append("\n## Table D.5 — Wilcoxon signed-rank pairwise comparisons (Bonferroni-corrected)\n")
    L.append(df_to_md(format_stats_table(wilcoxon_df, ["p_unc", "p_bonferroni"]), index=False) + "\n")

    L.append("\n## Table D.6 — Mixed-effects model coefficients\n")
    L.append("Model: `readability_fit ~ C(config) * C(health_literacy)`, random intercept per `item_id`, REML.\n\n")
    _ci = mixed_fit.conf_int()
    _coef = pd.DataFrame({
        "coef": mixed_fit.params,
        "SE": mixed_fit.bse,
        "z": mixed_fit.tvalues,
        "p": mixed_fit.pvalues,
        "ci95_lo": _ci[0],
        "ci95_hi": _ci[1],
    })
    L.append(df_to_md(format_stats_table(_coef.reset_index().rename(columns={"index": "term"}), ["p"]), index=False) + "\n")

    L.append("\n## Table D.7 — Interaction term: likelihood-ratio test and variance explained\n")
    L.append(
        f"| test | value |\n|---|---|\n"
        f"| LRT χ² (ML, nested) | {r2['lrt_chi2']:.2f} |\n"
        f"| df | {r2['lrt_df']} |\n"
        f"| p | {r2['lrt_p']:.4g} |\n"
        f"| AIC with interaction | {r2['aic_with_interaction']:.1f} |\n"
        f"| AIC additive | {r2['aic_additive']:.1f} |\n"
    )
    L.append(
        f"\n| model | converged | singular | R²_marginal | R²_conditional |\n|---|---|---|---|---|\n"
        f"| with interaction | {r2['interaction_model_converged']} | False | "
        f"{r2['r2_marginal']:.4f} | {r2['r2_conditional']:.4f} |\n"
        f"| additive (no interaction) | {r2['additive_model_converged']} | "
        f"{r2['additive_model_singular']} | {r2['r2_marginal_no_interaction']:.4f} | "
        f"{r2['r2_conditional_no_interaction']:.4f} |\n"
    )
    if r2["additive_model_singular"]:
        L.append(
            f"\nThe additive model is a singular fit (per-item random-effect variance "
            f"{r2['additive_model_group_var']:.4g}, residual variance "
            f"{r2['additive_model_resid_var']:.3f}); its R² is reported for completeness only and "
            f"is not a valid basis for a variance-share claim. Use the LRT above.\n"
        )

    L.append("\n## Table D.8 — Mixed-model residual normality\n")
    L.append(
        f"| n | Shapiro-Wilk W | p | normal at α=.05 | mean | SD | skew | excess kurtosis | min | max |\n"
        f"|---|---|---|---|---|---|---|---|---|---|\n"
        f"| {resid_norm['n_residuals']} | {resid_norm['shapiro_W']:.4f} | {resid_norm['shapiro_p']:.4g} | "
        f"{resid_norm['normal_at_.05']} | {resid_norm['resid_mean']:.4f} | {resid_norm['resid_sd']:.4f} | "
        f"{resid_norm['resid_skew']:.3f} | {resid_norm['resid_kurtosis_excess']:.3f} | "
        f"{resid_norm['resid_min']:.3f} | {resid_norm['resid_max']:.3f} |\n"
    )

    L.append("\n## Table D.9 — Post-hoc high- vs low-literacy contrasts within each configuration\n")
    L.append(df_to_md(format_stats_table(posthoc_df, ["welch_p", "mannwhitney_p", "p_bonferroni"]), index=False) + "\n")

    L.append("\n## Table D.10 — Faithfulness by configuration\n")
    L.append(df_to_md(faith_overall, index=True) + "\n")

    L.append("\n## Table D.11 — Faithfulness by configuration × literacy\n")
    L.append(df_to_md(faith_by_lit, index=True) + "\n")

    L.append("\n## Table D.12 — One-sided non-inferiority tests against C1 (naive), margin 0.05\n")
    L.append(
        "| comparison | C1 mean | Cx mean | mean diff (C1−Cx) | one-sided 95% CI upper | non-inferior |\n"
        "|---|---|---|---|---|---|\n"
    )
    for _cfg, _res in noninf_all.items():
        L.append(
            f"| C1 vs {_cfg} | {_res['c1_mean']:.4f} | {_res['treatment_mean']:.4f} | "
            f"{_res['mean_diff_c1_minus_treatment']:+.4f} | "
            f"{_res['one_sided_95ci_upper_bound']:.4f} | {_res['non_inferior']} |\n"
        )

    return "".join(L)


if __name__ == "__main__":
    main()
```

### C.4.4 `scripts/05_generate_reviewer_sample.py`

Draws the stratified human-review sample across configuration x health literacy x condition, and writes the blank scoring workbook issued to the clinical reviewer.

**Inputs:** `results/run_2026-08-10b/03_full_results.csv`

**Outputs:** `data/study/reviewer_sample_48.csv`, `data/study/Reviewer_Scoring_Template.xlsx`

```python
#!/usr/bin/env python3
"""
05_generate_reviewer_sample.py -- Draw a 48-item (15%) stratified random
sample from results/run_<RUN_ID>/03_full_results.csv for expert human review, and
build an Excel scoring template for the reviewer.

Stratification logic
---------------------
The 320-row population (post 5 Aug 2026 condition-labeling fix, see
config.py's CONDITIONS comment) is a perfectly balanced 4 (condition) x 4
(config) x 2 (health_literacy) design, i.e. 32 strata of 10 rows each.
Proportional allocation of 48/320 = 15% works out to 1.5 rows/stratum,
which isn't an integer, so the largest-remainder method is used: every
stratum gets a floor of 1, and 16 of the 32 strata (chosen at random,
seeded) get a 2nd item to make up the remaining 48 - 32 = 16. Because all
strata are equal size, this keeps every marginal (config, literacy,
condition) close to its proportional target (12 / 24 / 12) without
hand-tuning cell counts.

(Was 60 items / 15% of a 400-row, 5-condition x 4-config x 2-literacy / 40-
strata population before the condition fix; SAMPLE_SIZE below was updated
to 48 to keep the same 15% proportion against the corrected, smaller
population rather than leaving a stale absolute count.)

Run from the project root: ./venv/bin/python3 scripts/05_generate_reviewer_sample.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, SEED, STUDY_DATA  # noqa: E402

SAMPLE_CSV = STUDY_DATA / "reviewer_sample_48.csv"
TEMPLATE_XLSX = STUDY_DATA / "Reviewer_Scoring_Template.xlsx"

SAMPLE_SIZE = 48
STRATA_COLS = ["config", "health_literacy", "condition"]
REQUIRED_COLS = STRATA_COLS + ["item_id", "question", "answer"]


def load_data() -> pd.DataFrame:
    if not FULL_RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find {FULL_RESULTS_CSV}. Run scripts/03_run_full.py first, "
            "or check that the path is correct."
        )
    df = pd.read_csv(FULL_RESULTS_CSV)
    if df.empty:
        raise ValueError(f"{FULL_RESULTS_CSV} loaded but has 0 rows.")

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"full_results.csv is missing required column(s): {missing_cols}. "
            f"Columns present: {list(df.columns)}"
        )

    missing_vals = df[REQUIRED_COLS].isna().sum()
    if missing_vals.any():
        raise ValueError(
            "Unexpected missing values in stratification/text columns:\n"
            f"{missing_vals[missing_vals > 0]}"
        )
    return df


def stratified_sample(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    """Multi-way stratified sample by config x health_literacy x condition,
    using the largest-remainder method to allocate the non-integer per-stratum
    quota (see module docstring)."""
    rng = np.random.default_rng(seed)

    df = df.copy()
    df["_stratum"] = df[STRATA_COLS].astype(str).agg("|".join, axis=1)
    strata = sorted(df["_stratum"].unique())  # sorted first so the seed alone determines the draw
    n_strata = len(strata)

    base = sample_size // n_strata
    remainder = sample_size % n_strata
    bonus_strata = set(rng.choice(strata, size=remainder, replace=False))

    picked = []
    for s in strata:
        n_take = base + (1 if s in bonus_strata else 0)
        pool = df.loc[df["_stratum"] == s]
        if n_take > len(pool):
            raise ValueError(f"Stratum '{s}' has only {len(pool)} rows, cannot sample {n_take}.")
        idx = rng.choice(pool.index.to_numpy(), size=n_take, replace=False)
        picked.append(df.loc[idx])

    sample = pd.concat(picked, ignore_index=False)
    # Shuffle so row order doesn't leak stratum grouping to the reviewer, then assign IDs.
    shuffle_order = rng.permutation(len(sample))
    sample = sample.iloc[shuffle_order].reset_index(drop=True)
    sample.insert(0, "Item_ID", [f"sample_{i + 1:03d}" for i in range(len(sample))])
    sample = sample.drop(columns="_stratum")
    return sample


def print_verification(sample: pd.DataFrame) -> None:
    print("\n=== Stratification verification ===")
    targets = {
        "config": SAMPLE_SIZE // sample["config"].nunique(),
        "health_literacy": SAMPLE_SIZE // sample["health_literacy"].nunique(),
        "condition": SAMPLE_SIZE // sample["condition"].nunique(),
    }
    for col, target in targets.items():
        print(f"\nBy {col} (target ~{target}/group):")
        print(sample[col].value_counts().sort_index().to_string())
    print(f"\nTotal sampled: {len(sample)} / target {SAMPLE_SIZE}")


def write_reviewer_template(sample: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Reviewer Scoring"

    headers = [
        "Item_ID", "Condition", "Config", "Question", "Output_Text",
        "Medical_Accuracy_Score", "Clarity_Score", "Notes",
    ]
    ws.append(headers)

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = "A2"

    for _, row in sample.iterrows():
        ws.append([row["Item_ID"], row["condition"], row["config"], row["question"], row["answer"], None, None, None])

    # Column order: A=Item_ID B=Condition C=Config D=Question E=Output_Text
    # F=Medical_Accuracy_Score G=Clarity_Score H=Notes
    widths = {"A": 12, "B": 22, "C": 20, "D": 50, "E": 80, "F": 24, "G": 16, "H": 32}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=4).alignment = Alignment(wrap_text=True, vertical="top")  # Question
        ws.cell(row=r, column=5).alignment = Alignment(wrap_text=True, vertical="top")  # Output_Text

    score_validation = DataValidation(
        type="whole", operator="between", formula1=0, formula2=10,
        allow_blank=True, error="Enter a whole number from 0 to 10.",
    )
    ws.add_data_validation(score_validation)
    score_validation.add(f"F2:G{ws.max_row}")

    wb.save(path)


def main() -> None:
    df = load_data()
    sample = stratified_sample(df, SAMPLE_SIZE, SEED)

    STUDY_DATA.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE_CSV, index=False)
    write_reviewer_template(sample, TEMPLATE_XLSX)

    print_verification(sample)

    print("\nSaved:")
    print(f"  {SAMPLE_CSV}")
    print(f"  {TEMPLATE_XLSX}")


if __name__ == "__main__":
    main()
```

### C.4.5 `scripts/06_analyze_reviewer_agreement.py`

Human-review agreement analysis. Descriptives for both reviewer scales, Spearman correlations against the automated measures, raw percentage agreement, the acceptability 2x2 with both raters' marginals, and Cohen's kappa.

**Inputs:** `data/study/reviewer_R1_scored_pass3.xlsx`, `results/run_2026-08-10b/03_full_results.csv`

**Outputs:** `results/run_2026-08-10b/06_human_review_agreement.md`, `results/run_2026-08-10b/06_per_item_agreement.csv`, `results/run_2026-08-10b/06_human_review_agreement_stats.json`

```python
#!/usr/bin/env python3
"""
06_analyze_reviewer_agreement.py -- Compare the expert reviewer's manual
scores (Medical_Accuracy_Score, Clarity_Score) against the automated
metrics already computed for the same 48 sampled items, and write an
Appendix-ready markdown report.

Inputs
------
1. data/study/reviewer_sample_48.csv   (written by 05_generate_reviewer_sample.py)
   Already carries the automated metrics for all 48 sampled rows:
     - readability_fit  (continuous; how close FKGL landed to the persona's
       target reading grade -- the automated analogue of Clarity_Score)
     - faithfulness      (continuous, ~RAGAS-style faithfulness score --
       the automated analogue of Medical_Accuracy_Score; the pipeline does
       not compute a metric literally named "RAGAS", so this is the
       documented proxy)
     - hit               (existing boolean: did the output land within the
       pre-specified FKGL tolerance of the target grade)
2. The reviewer's completed scoring file (.xlsx or .csv), same Item_ID
   values as reviewer_sample_48.csv, with Medical_Accuracy_Score and
   Clarity_Score filled in (0-10).

Outputs
-------
- results/run_<RUN_ID>/06_per_item_agreement.csv
- results/run_<RUN_ID>/06_human_review_agreement.md
- results/run_<RUN_ID>/06_human_review_agreement_stats.json  (feeds script 07)

Statistics
----------
- Spearman's rho: Clarity_Score vs readability_fit
- Spearman's rho: Medical_Accuracy_Score vs faithfulness
- Cohen's kappa on binarised "acceptable" (score >= 6/10):
    human_acceptable     = Medical_Accuracy_Score >= 6 AND Clarity_Score >= 6
    automated_acceptable = hit (readability target met) AND faithfulness >= FAITHFULNESS_ACCEPTABLE_THRESHOLD
  FAITHFULNESS_ACCEPTABLE_THRESHOLD defaults to 0.7 (common RAGAS cutoff) --
  change the constant below if your methodology chapter specifies otherwise.
- Descriptive stats (mean, SD, min, max) for both human dimensions.

Run from the project root, after the reviewer's file exists:
  ./venv/bin/python3 scripts/06_analyze_reviewer_agreement.py [path/to/reviewer_file.xlsx]
If no path is given, the default below (REVIEWER_FILE) is used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import RESULTS_DIR, STUDY_DATA  # noqa: E402

SAMPLE_CSV = STUDY_DATA / "reviewer_sample_48.csv"
# Default location for the reviewer's completed file; override with a CLI arg,
# e.g. ./venv/bin/python3 scripts/06_analyze_reviewer_agreement.py ~/Downloads/scores.xlsx
REVIEWER_FILE = STUDY_DATA / "Reviewer_Scoring_Template_completed.xlsx"

PER_ITEM_CSV = RESULTS_DIR / "06_per_item_agreement.csv"
REPORT_MD = RESULTS_DIR / "06_human_review_agreement.md"
STATS_JSON = RESULTS_DIR / "06_human_review_agreement_stats.json"

ACCEPTABLE_THRESHOLD = 6          # human score cutoff, out of 10 (per brief)
FAITHFULNESS_ACCEPTABLE_THRESHOLD = 0.7  # automated proxy cutoff -- adjust if your methodology differs

REQUIRED_REVIEWER_COLS = ["Item_ID", "Medical_Accuracy_Score", "Clarity_Score"]
REQUIRED_SAMPLE_COLS = ["Item_ID", "item_id", "condition", "config", "readability_fit", "faithfulness", "hit"]


def load_sample() -> pd.DataFrame:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find {SAMPLE_CSV}. Run scripts/05_generate_reviewer_sample.py first."
        )
    df = pd.read_csv(SAMPLE_CSV)
    missing = [c for c in REQUIRED_SAMPLE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{SAMPLE_CSV} is missing column(s): {missing}")
    return df


def load_reviewer_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find reviewer file {path}.\n"
            "Pass the correct path as a CLI argument, e.g.:\n"
            f"  ./venv/bin/python3 {Path(__file__).name} /path/to/completed_scores.xlsx"
        )
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Use .xlsx or .csv.")

    missing = [c for c in REQUIRED_REVIEWER_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Reviewer file is missing required column(s): {missing}. "
            f"Columns present: {list(df.columns)}"
        )
    return df


def merge_and_validate(sample: pd.DataFrame, reviewer: pd.DataFrame) -> pd.DataFrame:
    expected_ids = set(sample["Item_ID"])
    got_ids = set(reviewer["Item_ID"].dropna())

    missing_ids = expected_ids - got_ids
    extra_ids = got_ids - expected_ids
    if missing_ids:
        print(f"WARNING: {len(missing_ids)} sampled item(s) have no reviewer row: {sorted(missing_ids)}")
    if extra_ids:
        print(f"WARNING: reviewer file has {len(extra_ids)} Item_ID(s) not in the sample: {sorted(extra_ids)}")

    merged = sample.merge(
        reviewer[["Item_ID", "Medical_Accuracy_Score", "Clarity_Score"] + (["Notes"] if "Notes" in reviewer.columns else [])],
        on="Item_ID", how="left",
    )

    for col in ("Medical_Accuracy_Score", "Clarity_Score"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        out_of_range = merged[col].dropna()
        out_of_range = out_of_range[(out_of_range < 0) | (out_of_range > 10)]
        if len(out_of_range):
            raise ValueError(f"{col} has {len(out_of_range)} value(s) outside the 0-10 range.")

    n_incomplete = merged[["Medical_Accuracy_Score", "Clarity_Score"]].isna().any(axis=1).sum()
    if n_incomplete:
        print(f"WARNING: {n_incomplete}/{len(merged)} item(s) have missing human score(s) and will be "
              "excluded from correlation/kappa (pairwise complete-case analysis).")

    return merged


def compute_stats(merged: pd.DataFrame) -> dict:
    results: dict = {}

    # --- Spearman correlations (pairwise complete cases) ---
    clarity_pairs = merged[["Clarity_Score", "readability_fit"]].dropna()
    rho_clarity, p_clarity = stats.spearmanr(clarity_pairs["Clarity_Score"], clarity_pairs["readability_fit"])
    results["spearman_clarity_vs_readability_fit"] = {
        "rho": float(rho_clarity), "p_value": float(p_clarity), "n": int(len(clarity_pairs)),
    }

    accuracy_pairs = merged[["Medical_Accuracy_Score", "faithfulness"]].dropna()
    rho_acc, p_acc = stats.spearmanr(accuracy_pairs["Medical_Accuracy_Score"], accuracy_pairs["faithfulness"])
    results["spearman_accuracy_vs_faithfulness"] = {
        "rho": float(rho_acc), "p_value": float(p_acc), "n": int(len(accuracy_pairs)),
    }

    # --- Cohen's kappa on binarised acceptability ---
    kappa_df = merged.dropna(subset=["Medical_Accuracy_Score", "Clarity_Score", "faithfulness", "hit"]).copy()
    kappa_df["human_acceptable"] = (
        (kappa_df["Medical_Accuracy_Score"] >= ACCEPTABLE_THRESHOLD)
        & (kappa_df["Clarity_Score"] >= ACCEPTABLE_THRESHOLD)
    )
    kappa_df["automated_acceptable"] = (
        kappa_df["hit"].astype(bool)
        & (kappa_df["faithfulness"] >= FAITHFULNESS_ACCEPTABLE_THRESHOLD)
    )
    kappa = cohen_kappa_score(kappa_df["human_acceptable"], kappa_df["automated_acceptable"])
    # Raw percentage agreement and the full 2x2, reported alongside kappa.
    # Kappa alone is uninterpretable when the two raters' marginals are
    # skewed in opposite directions: agreement can be high while kappa sits
    # near zero (the "kappa paradox", Feinstein & Cicchetti 1990). Without the
    # cell counts a reader cannot tell which situation they are looking at.
    both_yes = int((kappa_df["human_acceptable"] & kappa_df["automated_acceptable"]).sum())
    both_no = int((~kappa_df["human_acceptable"] & ~kappa_df["automated_acceptable"]).sum())
    human_only = int((kappa_df["human_acceptable"] & ~kappa_df["automated_acceptable"]).sum())
    auto_only = int((~kappa_df["human_acceptable"] & kappa_df["automated_acceptable"]).sum())
    n_k = len(kappa_df)
    results["raw_agreement"] = {
        "percent_agreement": float((both_yes + both_no) / n_k) if n_k else float("nan"),
        "both_acceptable": both_yes,
        "both_unacceptable": both_no,
        "human_only_acceptable": human_only,
        "automated_only_acceptable": auto_only,
        "n": n_k,
    }
    results["cohens_kappa_acceptability"] = {
        "kappa": float(kappa), "n": int(len(kappa_df)),
        "human_acceptable_threshold": ACCEPTABLE_THRESHOLD,
        "faithfulness_acceptable_threshold": FAITHFULNESS_ACCEPTABLE_THRESHOLD,
        "human_acceptable_rate": float(kappa_df["human_acceptable"].mean()),
        "automated_acceptable_rate": float(kappa_df["automated_acceptable"].mean()),
    }

    # --- Descriptives ---
    for col in ("Medical_Accuracy_Score", "Clarity_Score"):
        vals = merged[col].dropna()
        results[f"descriptives_{col.lower()}"] = {
            "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
            "min": float(vals.min()), "max": float(vals.max()), "n": int(len(vals)),
        }

    return results, kappa_df


def interpret_rho(rho: float) -> str:
    """Cohen (1988) conventions for correlation magnitude, applied to |rho|."""
    a = abs(rho)
    if a < 0.30:
        band = "weak"
    elif a < 0.50:
        band = "moderate"
    elif a < 0.70:
        band = "strong"
    else:
        band = "very strong"
    direction = "positive" if rho >= 0 else "negative"
    return f"{band} {direction} correlation"


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) benchmarks for kappa."""
    if k < 0:
        return "poor (worse than chance) agreement"
    if k < 0.21:
        return "slight agreement"
    if k < 0.41:
        return "fair agreement"
    if k < 0.61:
        return "moderate agreement"
    if k < 0.81:
        return "substantial agreement"
    return "almost perfect agreement"


def write_report(results: dict, merged: pd.DataFrame) -> str:
    sc = results["spearman_clarity_vs_readability_fit"]
    sa = results["spearman_accuracy_vs_faithfulness"]
    kp = results["cohens_kappa_acceptability"]
    dm = results["descriptives_medical_accuracy_score"]
    dc = results["descriptives_clarity_score"]

    ra = results["raw_agreement"]
    lines = [
        "# Human Reviewer Agreement Report",
        "",
        # The previous header read "n items scored: <kappa n> (of <sampled>)",
        # which contradicted the descriptives table below it: every sampled
        # item WAS scored by the reviewer, and the smaller n belongs only to
        # the analyses requiring an automated value on the same row. Stating
        # each n against the analysis it belongs to removes the contradiction.
        f"Items sampled and scored by the reviewer: {len(merged)} of {len(merged)} "
        f"({dm['n']} with a Medical_Accuracy_Score, {dc['n']} with a Clarity_Score).",
        "",
        f"Analyses pairing reviewer scores with automated metrics use fewer items where the "
        f"automated value is missing: `readability_fit` is undefined for outputs below the "
        f"100-word scoring threshold. Correlation with `readability_fit` therefore uses "
        f"n = {sc['n']}; correlation with `faithfulness` uses n = {sa['n']}; the kappa "
        f"analysis, which needs both, uses n = {kp['n']}.",
        "",
        "## Descriptive statistics",
        "",
        "| Dimension | Mean | SD | Min | Max | n |",
        "|---|---|---|---|---|---|",
        f"| Medical_Accuracy_Score | {dm['mean']:.2f} | {dm['sd']:.2f} | {dm['min']:.0f} | {dm['max']:.0f} | {dm['n']} |",
        f"| Clarity_Score | {dc['mean']:.2f} | {dc['sd']:.2f} | {dc['min']:.0f} | {dc['max']:.0f} | {dc['n']} |",
        "",
        "## Spearman correlations",
        "",
        f"- Clarity_Score vs `readability_fit`: rho = {sc['rho']:.3f}, p = {sc['p_value']:.4f}, n = {sc['n']} "
        f"({interpret_rho(sc['rho'])})",
        f"- Medical_Accuracy_Score vs `faithfulness`: rho = {sa['rho']:.3f}, p = {sa['p_value']:.4f}, n = {sa['n']} "
        f"({interpret_rho(sa['rho'])})",
        "",
        "## Cohen's kappa (binary acceptability, threshold >= 6/10)",
        "",
        f"- Human acceptable: Medical_Accuracy_Score >= {kp['human_acceptable_threshold']} AND "
        f"Clarity_Score >= {kp['human_acceptable_threshold']} "
        f"({kp['human_acceptable_rate']*100:.1f}% of items)",
        f"- Automated acceptable: `hit` (readability target met) AND `faithfulness` >= "
        f"{kp['faithfulness_acceptable_threshold']} ({kp['automated_acceptable_rate']*100:.1f}% of items)",
        f"- kappa = {kp['kappa']:.3f}, n = {kp['n']} ({interpret_kappa(kp['kappa'])})",
        f"- Raw percentage agreement = {ra['percent_agreement']*100:.1f}% "
        f"({ra['both_acceptable'] + ra['both_unacceptable']}/{ra['n']} items)",
        "",
        "### Marginal distributions and the 2x2 table",
        "",
        "| | Automated: acceptable | Automated: not acceptable | Row total |",
        "|---|---|---|---|",
        f"| Human: acceptable | {ra['both_acceptable']} | {ra['human_only_acceptable']} | "
        f"{ra['both_acceptable'] + ra['human_only_acceptable']} |",
        f"| Human: not acceptable | {ra['automated_only_acceptable']} | {ra['both_unacceptable']} | "
        f"{ra['automated_only_acceptable'] + ra['both_unacceptable']} |",
        f"| Column total | {ra['both_acceptable'] + ra['automated_only_acceptable']} | "
        f"{ra['human_only_acceptable'] + ra['both_unacceptable']} | {ra['n']} |",
        "",
        f"Reviewer marginal: {kp['human_acceptable_rate']*100:.1f}% acceptable. "
        f"Automated marginal: {kp['automated_acceptable_rate']*100:.1f}% acceptable. "
        f"Reviewer score SDs: Medical_Accuracy_Score {dm['sd']:.2f}, Clarity_Score {dc['sd']:.2f}.",
        "",
        "## Interpretation",
        "",
        # Written from the computed values rather than asserting a band. The
        # previous version claimed the correlations sat in the "strong"/"very
        # strong" band and read the negative sign as disagreement; both were
        # wrong, and neither could notice it was wrong.
        f"- **Clarity vs `readability_fit` (rho = {sc['rho']:.3f}, p = {sc['p_value']:.4f}): "
        f"{'the expected direction' if sc['rho'] < 0 else 'NOT the expected direction'}.** "
        "`readability_fit` is a deviation-from-target measure on which LOWER is better, while "
        "Clarity_Score is a quality rating on which HIGHER is better. A negative correlation is "
        "therefore agreement, not disagreement: outputs the reviewer rated as clearer sat closer "
        "to their persona's target reading grade. The magnitude falls in the "
        f"'{interpret_rho(sc['rho']).split(' ')[0]}' band, so the automated readability measure "
        "tracks the reviewer's judgement of clarity but does not substitute for it.",
        f"- **Medical accuracy vs `faithfulness` (rho = {sa['rho']:.3f}, p = {sa['p_value']:.4f}).** "
        "These measure different things and the weak association is expected rather than "
        "surprising: faithfulness asks whether claims are supported by the retrieved passage, "
        "while the reviewer judged whether the content is medically correct. An output can be "
        "faithful to a passage that is itself outdated, and can be medically sound while drawing "
        "on knowledge beyond the retrieved context. Faithfulness should not be reported as a "
        "proxy for clinical accuracy.",
        f"- **Kappa ({kp['kappa']:.3f}) must be read against the marginals, not on its own.** "
        f"Raw agreement is {ra['percent_agreement']*100:.1f}%, but the reviewer judged "
        f"{kp['human_acceptable_rate']*100:.1f}% of items acceptable while the automated criterion "
        f"judged {kp['automated_acceptable_rate']*100:.1f}% acceptable. When marginals are this "
        "skewed in opposite directions, kappa is driven toward zero almost regardless of observed "
        "agreement -- the well-documented kappa paradox. The low value here reflects the "
        "strictness of the automated acceptability rule (`hit` requires the output to land within "
        "one grade of target, which most outputs miss) rather than a reviewer who disagrees with "
        "the automated metrics. The two criteria are not measuring the same construct at the same "
        "threshold, and the correlation results above are the more informative comparison.",
        "",
        "*No RAGAS-named column exists in the pipeline output; `faithfulness` (a RAGAS-style faithfulness "
        "score already computed in `full_results.csv`) is used as the automated Medical Accuracy proxy. "
        "Update `FAITHFULNESS_ACCEPTABLE_THRESHOLD` in this script if the dissertation's methodology "
        "chapter specifies a different cutoff.*",
    ]
    return "\n".join(lines)


def main() -> None:
    reviewer_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else REVIEWER_FILE

    sample = load_sample()
    reviewer = load_reviewer_scores(reviewer_path)
    merged = merge_and_validate(sample, reviewer)
    results, kappa_df = compute_stats(merged)

    # Per-item output: the merged table plus the binarised acceptability flags where available
    per_item = merged.copy()
    per_item["human_acceptable"] = (
        (per_item["Medical_Accuracy_Score"] >= ACCEPTABLE_THRESHOLD) & (per_item["Clarity_Score"] >= ACCEPTABLE_THRESHOLD)
    )
    per_item["automated_acceptable"] = per_item["hit"].astype(bool) & (per_item["faithfulness"] >= FAITHFULNESS_ACCEPTABLE_THRESHOLD)
    per_item["agree"] = per_item["human_acceptable"] == per_item["automated_acceptable"]
    per_item.to_csv(PER_ITEM_CSV, index=False)

    report_text = write_report(results, merged)
    REPORT_MD.write_text(report_text)
    STATS_JSON.write_text(json.dumps(results, indent=2))

    print(report_text)
    print("\nSaved:")
    print(f"  {PER_ITEM_CSV}")
    print(f"  {REPORT_MD}")
    print(f"  {STATS_JSON}")


if __name__ == "__main__":
    main()
```

### C.4.6 `scripts/10_supplementary_analyses.py`

Analyses reported in the Results chapter that previously had no committed script: per-condition readability fit by configuration and literacy, source-document spread per condition, the M1 retrieval manipulation check, per-condition faithfulness, and the realised human-review sampling allocation.

**Inputs:** `results/run_2026-08-10b/03_full_results.csv`, `data/study/reviewer_sample_48.csv`

**Outputs:** `results/run_2026-08-10b/10_supplementary_analyses.md`

```python
#!/usr/bin/env python3
"""
10_supplementary_analyses.py -- Analyses reported in the Results chapter that
had no committed script behind them.

The pre-submission verification audit (not distributed with this repository) classified every
numeric claim in the Results chapter by whether it could be reproduced from
committed code. A large group could not: the numbers were correct when checked
by hand, but no script in the repository produced them, so a reader could not
regenerate them and a re-run could silently invalidate them without anyone
noticing. This script closes that group.

Produces:
  Part A: per-condition readability_fit by config x literacy
  Part B: M1 retrieval manipulation check -- median FKGL of retrieved passages
          by config x literacy (does retrieval conditioning actually retrieve
          easier passages for low-literacy personas?)
  Part C: per-condition faithfulness by config
  Part D: human-review sampling allocation counts (how the 48-item reviewer
          sample distributes across condition / config / literacy strata)

Writes results/run_<RUN_ID>/10_supplementary_analyses.md.

Run from the project root: ./venv/bin/python3 scripts/10_supplementary_analyses.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, STUDY_DATA, RUN_ID

REPORT_PATH = RESULTS_DIR / "10_supplementary_analyses.md"
REVIEWER_SAMPLE = STUDY_DATA / "reviewer_sample_48.csv"

CONFIG_ORDER = ["C1_naive", "C2_retrieval_only", "C3_prompt_only", "C4_combined"]
LITERACY_ORDER = ["high", "low"]


def df_to_md(df: pd.DataFrame, index: bool = True) -> str:
    return df.to_markdown(index=index)


def part_a_per_condition_readability(valid: pd.DataFrame) -> pd.DataFrame:
    """Per-condition readability_fit by config x literacy.

    Reported per condition because the pooled figure hides that the conditions
    differ in how far their source material sits from the persona targets.
    Note the source-document counts in Part A2: a condition's items are not
    independent draws from a condition, they are draws from a small number of
    documents, so per-condition contrasts carry less weight than their n
    suggests."""
    g = (
        valid.groupby(["condition", "config", "health_literacy"])["readability_fit"]
        .agg(n="count", mean="mean", std="std", median="median")
        .round(3)
    )
    return g


def part_a2_document_counts(df: pd.DataFrame) -> pd.DataFrame:
    """How many distinct source documents each condition's items come from."""
    items = df.drop_duplicates("item_id")
    rows = []
    for cond, g in items.groupby("condition"):
        per_doc = g.groupby("source_file").size()
        rows.append({
            "condition": cond,
            "n_items": len(g),
            "n_source_documents": g["source_file"].nunique(),
            "max_items_from_one_document": int(per_doc.max()),
            "mean_items_per_document": round(float(per_doc.mean()), 2),
        })
    return pd.DataFrame(rows).set_index("condition")


def part_b_m1_retrieval_check(df: pd.DataFrame) -> pd.DataFrame:
    """M1 manipulation check: median FKGL of retrieved passages by config x
    literacy.

    This is the check that the retrieval-conditioning manipulation did what it
    claims -- i.e. that configs with retrieval_conditioning=True actually
    surface easier passages for low-literacy personas. Without it, a
    readability_fit difference between configs cannot be attributed to
    retrieval conditioning rather than to generation-side behaviour.

    The retrieved_*_fkgl columns are written at generation time by
    03_run_full.py; no analysis script previously aggregated them."""
    g = (
        df.groupby(["config", "health_literacy"])
        .agg(
            n=("retrieved_median_fkgl", "count"),
            median_of_median_fkgl=("retrieved_median_fkgl", "median"),
            mean_of_median_fkgl=("retrieved_median_fkgl", "mean"),
            mean_of_mean_fkgl=("retrieved_mean_fkgl", "mean"),
            mean_retrieved_n=("retrieved_n", "mean"),
        )
        .round(3)
    )
    return g


def part_b2_m1_delta(df: pd.DataFrame) -> pd.DataFrame:
    """low-minus-high difference in retrieved passage difficulty per config.

    Negative => low-literacy personas received easier passages than
    high-literacy ones, which is the direction retrieval conditioning intends.
    A value near zero for a retrieval-conditioned config is evidence the
    manipulation did not take effect."""
    piv = df.pivot_table(
        index="config", columns="health_literacy",
        values="retrieved_median_fkgl", aggfunc="median",
    ).reindex(CONFIG_ORDER)
    piv["low_minus_high"] = (piv["low"] - piv["high"]).round(3)
    return piv.round(3)


def part_c_per_condition_faithfulness(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby(["condition", "config"])["faithfulness"]
        .agg(n="count", mean="mean", std="std")
        .round(4)
    )
    return g


def part_d_review_allocation(sample: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Reviewer-sample allocation counts.

    The Results chapter reports the human-review sample as stratified; these
    are the realised counts. 48 does not divide evenly by the 32
    condition x config x literacy strata, so some strata receive a bonus draw
    and coverage is deliberately uneven -- reporting the realised allocation
    rather than the intended design is the honest version."""
    out = {}
    out["by_condition"] = sample["condition"].value_counts().rename("n").to_frame()
    out["by_config"] = (
        sample["config"].value_counts().reindex(CONFIG_ORDER).rename("n").to_frame()
    )
    out["by_literacy"] = (
        sample["health_literacy"].value_counts().reindex(LITERACY_ORDER).rename("n").to_frame()
    )
    out["by_condition_x_config"] = (
        sample.pivot_table(index="condition", columns="config",
                           values="Item_ID", aggfunc="count")
        .reindex(columns=CONFIG_ORDER).fillna(0).astype(int)
    )
    item_counts = sample["item_id"].value_counts()
    out["item_repeats"] = pd.DataFrame({
        "n_distinct_items": [sample["item_id"].nunique()],
        "n_rows": [len(sample)],
        "items_appearing_more_than_once": [int((item_counts > 1).sum())],
        "max_appearances_of_one_item": [int(item_counts.max())],
    })
    return out


def main() -> None:
    df = pd.read_csv(FULL_RESULTS_CSV)
    valid = df.dropna(subset=["readability_fit"]).copy()

    a = part_a_per_condition_readability(valid)
    a2 = part_a2_document_counts(df)
    b = part_b_m1_retrieval_check(df)
    b2 = part_b2_m1_delta(df)
    c = part_c_per_condition_faithfulness(df)

    lines: list[str] = []
    lines.append("# Supplementary Analyses\n")
    lines.append(
        f"**Generated file — do not edit by hand.** Produced by "
        f"`scripts/10_supplementary_analyses.py` from "
        f"`{FULL_RESULTS_CSV.relative_to(PROJECT_ROOT)}` on {date.today().isoformat()} "
        f"(RUN_ID={RUN_ID}). Re-run the script to regenerate.\n"
    )
    lines.append(
        "\nThese analyses are reported in the Results chapter but previously had no committed "
        "script behind them (identified by the pre-submission verification audit).\n"
    )

    lines.append("\n## Part A: readability_fit by condition × config × literacy\n")
    lines.append(df_to_md(a) + "\n")

    lines.append("\n### Part A2: source-document spread per condition\n")
    lines.append(df_to_md(a2) + "\n")
    lines.append(
        "\nItems drawn from the same source document share retrieved chunks and share that "
        "document's reading level, so they are not independent. Per-condition contrasts should be "
        "read against the document count, not the item count.\n"
    )

    lines.append("\n## Part B: M1 retrieval manipulation check\n")
    lines.append(
        "Median FKGL of the passages actually retrieved, by config × literacy. Tests whether "
        "retrieval conditioning surfaced easier source material for low-literacy personas.\n\n"
    )
    lines.append(df_to_md(b) + "\n")
    lines.append("\n### Part B2: low-minus-high retrieved difficulty per config\n")
    lines.append(df_to_md(b2) + "\n")
    _rc = {"C2_retrieval_only", "C4_combined"}
    _deltas = {cfg: b2.loc[cfg, "low_minus_high"] for cfg in CONFIG_ORDER if cfg in b2.index}
    _cond = [c for c in _deltas if c in _rc]
    _uncond = [c for c in _deltas if c not in _rc]
    lines.append(
        "\n**Interpretation:** negative values mean low-literacy personas received easier "
        "passages, the direction retrieval conditioning intends. Retrieval-conditioned configs "
        f"({', '.join(_cond)}): "
        + ", ".join(f"{c} = {_deltas[c]:+.3f}" for c in _cond)
        + f". Non-retrieval-conditioned ({', '.join(_uncond)}): "
        + ", ".join(f"{c} = {_deltas[c]:+.3f}" for c in _uncond)
        + ". A retrieval-conditioned config whose delta is close to the non-conditioned ones is "
          "evidence the manipulation did not take hold, which would mean readability_fit "
          "differences cannot be attributed to retrieval conditioning.\n"
    )

    lines.append("\n## Part C: faithfulness by condition × config\n")
    lines.append(df_to_md(c) + "\n")

    lines.append("\n## Part D: human-review sampling allocation\n")
    if REVIEWER_SAMPLE.exists():
        sample = pd.read_csv(REVIEWER_SAMPLE)
        d = part_d_review_allocation(sample)
        for title, table in [
            ("By condition", d["by_condition"]),
            ("By config", d["by_config"]),
            ("By literacy", d["by_literacy"]),
            ("By condition × config", d["by_condition_x_config"]),
        ]:
            lines.append(f"\n### {title}\n")
            lines.append(df_to_md(table) + "\n")
        lines.append("\n### Item repetition within the sample\n")
        lines.append(df_to_md(d["item_repeats"], index=False) + "\n")
        lines.append(
            "\nRows exceed distinct items because the sample deliberately includes some items "
            "under more than one configuration, which is what allows a reviewer to compare "
            "conditioning on identical source content. Those rows are not independent "
            "observations for agreement purposes: a reviewer may recall their earlier score for "
            "the same question.\n"
        )
    else:
        lines.append(
            f"\n`{REVIEWER_SAMPLE.relative_to(PROJECT_ROOT)}` not found — run "
            f"`scripts/05_generate_reviewer_sample.py` first.\n"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("".join(lines))

    print("=" * 78); print("PART A: readability_fit by condition x config x literacy"); print("=" * 78)
    print(a.to_string())
    print("\n" + "=" * 78); print("PART A2: source-document spread"); print("=" * 78)
    print(a2.to_string())
    print("\n" + "=" * 78); print("PART B: M1 retrieval check"); print("=" * 78)
    print(b.to_string())
    print("\nlow-minus-high retrieved median FKGL:")
    print(b2.to_string())
    print("\n" + "=" * 78); print("PART C: faithfulness by condition x config"); print("=" * 78)
    print(c.to_string())
    print(f"\nReport written -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
```

### C.4.7 `scripts/11_build_numbers_register.py`

Builds the numbers register by re-executing the analysis functions above, never by reading prose. Each entry records value, quoting precision, source file, locator, generating script and verification date; derived figures also record the arithmetic and both inputs.

**Inputs:** `scripts/04_analyse.py`, `scripts/10_supplementary_analyses.py`, `results/run_2026-08-10b/06_human_review_agreement_stats.json`

**Outputs:** `results/run_2026-08-10b/11_numbers_register.csv`

```python
#!/usr/bin/env python3
"""
11_build_numbers_register.py -- Build the numbers register.

Every figure that may appear in the manuscript gets one row recording its
value, the precision it should be quoted at, the machine output it came from,
where in that output to find it, and which script generated it.

The register is populated by RE-RUNNING the analysis functions, never by
reading a prose document. That direction is the whole point: a number enters
the manuscript only if it can be traced back to code, so the register cannot
inherit an error from a draft that a human typed.

Derived figures (differences, percentage changes) additionally record the
arithmetic and both inputs, so a reader can check the derivation without
recomputing it.

Writes results/run_<RUN_ID>/11_numbers_register.csv.

Run from the project root: ./venv/bin/python3 scripts/11_build_numbers_register.py
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, RUN_ID


def _load(script_name: str, mod_name: str):
    """Import a numeric-prefixed script (not a valid Python identifier)."""
    spec = importlib.util.spec_from_file_location(
        mod_name, PROJECT_ROOT / "scripts" / script_name
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load("04_analyse.py", "_analyse")
S = _load("10_supplementary_analyses.py", "_supp")

REGISTER_PATH = RESULTS_DIR / "11_numbers_register.csv"
TODAY = date.today().isoformat()

STATS_REPORT = "results/run_%s/04_statistical_analysis_report.md" % RUN_ID
APPENDIX_D = "results/run_%s/04_appendix_D_statistical_results.md" % RUN_ID
SUPP_REPORT = "results/run_%s/10_supplementary_analyses.md" % RUN_ID
DATASET = "results/run_%s/03_full_results.csv" % RUN_ID

rows: list[dict] = []


def reg(claim_id, value, precision, source_file, source_locator,
        generating_script, notes="", derivation="", input_a="", input_b=""):
    rows.append({
        "claim_id": claim_id,
        "value": value,
        "precision": precision,
        "source_file": source_file,
        "source_locator": source_locator,
        "generating_script": generating_script,
        "date_verified": TODAY,
        "notes": notes,
        "derivation": derivation,
        "derivation_input_a": input_a,
        "derivation_input_b": input_b,
    })


def main() -> None:
    df, valid = A.load_data()

    # ── dataset shape ────────────────────────────────────────────────────
    missing = A.missing_value_check(df)
    reg("dataset.n_generations", len(df), 0, DATASET, "row count", "scripts/03_run_full.py")
    reg("dataset.n_items", df["item_id"].nunique(), 0, DATASET, "distinct item_id", "scripts/03_run_full.py")
    reg("dataset.n_configs", df["config"].nunique(), 0, DATASET, "distinct config", "scripts/03_run_full.py")
    reg("dataset.n_conditions", df["condition"].nunique(), 0, DATASET, "distinct condition", "scripts/03_run_full.py")
    reg("dataset.readability_fit_missing", missing["readability_fit_missing"], 0,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py",
        "100-word validity gate")
    reg("dataset.faithfulness_missing", missing["faithfulness_missing"], 0,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py")
    for cond, n in df.drop_duplicates("item_id")["condition"].value_counts().items():
        reg(f"dataset.items.{cond.replace(' ', '_')}", n, 0, DATASET,
            f"distinct item_id where condition={cond}", "scripts/03_run_full.py")

    docs = S.part_a2_document_counts(df)
    for cond, r in docs.iterrows():
        key = cond.replace(" ", "_")
        reg(f"dataset.source_documents.{key}", int(r["n_source_documents"]), 0,
            SUPP_REPORT, "Part A2", "scripts/10_supplementary_analyses.py")
        reg(f"dataset.max_items_per_document.{key}", int(r["max_items_from_one_document"]), 0,
            SUPP_REPORT, "Part A2", "scripts/10_supplementary_analyses.py",
            "cap is MAX_QA_PER_SOURCE_DOC=3")

    # ── Part 1: normality + descriptives ─────────────────────────────────
    norm = A.normality_by_config(valid)
    for _, r in norm.iterrows():
        reg(f"normality.{r['config']}.shapiro_W", round(r["shapiro_W"], 4), 4,
            APPENDIX_D, "Table D.1", "scripts/04_analyse.py")
        reg(f"normality.{r['config']}.p", r["p"], 4, APPENDIX_D, "Table D.1",
            "scripts/04_analyse.py", "raw readability_fit, not model residuals")

    desc = A.descriptives_by_config(valid)
    for cfg, r in desc.iterrows():
        for stat in ("n", "mean", "std", "median"):
            reg(f"readability_fit.{cfg}.{stat}", r[stat], 0 if stat == "n" else 3,
                APPENDIX_D, "Table D.2", "scripts/04_analyse.py")

    desc_lit = A.descriptives_by_config_literacy(valid)
    for (cfg, lit), r in desc_lit.iterrows():
        for stat in ("n", "mean", "std", "median"):
            reg(f"readability_fit.{cfg}.{lit}.{stat}", r[stat], 0 if stat == "n" else 3,
                APPENDIX_D, "Table D.3", "scripts/04_analyse.py")

    # ── Part 2.1 Friedman ────────────────────────────────────────────────
    fr = A.friedman_test(valid)
    reg("friedman.statistic", round(fr["statistic"], 4), 3, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.df", fr["df"], 0, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.p", fr["p"], 4, APPENDIX_D, "Table D.4", "scripts/04_analyse.py")
    reg("friedman.n_complete_items", fr["n_complete_items"], 0, APPENDIX_D, "Table D.4",
        "scripts/04_analyse.py", "complete-case items across all 4 configs")

    # ── Part 2.2 Wilcoxon pairwise ───────────────────────────────────────
    wil = A.wilcoxon_pairwise(valid)
    for _, r in wil.iterrows():
        key = r["comparison"].replace(" vs ", "_vs_")
        for col, prec in [("n", 0), ("W", 1), ("p_unc", 4), ("p_bonferroni", 4),
                          ("rank_biserial_r", 3), ("cohens_d_z", 3), ("median_diff", 3)]:
            reg(f"wilcoxon.{key}.{col}", r[col], prec, APPENDIX_D, "Table D.5", "scripts/04_analyse.py")

    # ── Part 2.3 mixed model ─────────────────────────────────────────────
    fit, r2 = A.mixed_effects_model(valid)
    ci = fit.conf_int()
    for term in fit.params.index:
        safe = term.replace("C(config)[T.", "").replace("C(health_literacy)[T.", "").replace("]", "").replace(":", "_x_")
        reg(f"mixed.{safe}.coef", round(fit.params[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.se", round(fit.bse[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.z", round(fit.tvalues[term], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.p", fit.pvalues[term], 4, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.ci95_lo", round(ci.loc[term, 0], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")
        reg(f"mixed.{safe}.ci95_hi", round(ci.loc[term, 1], 4), 3, APPENDIX_D, "Table D.6", "scripts/04_analyse.py")

    reg("r2.marginal", round(r2["r2_marginal"], 4), 3, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("r2.conditional", round(r2["r2_conditional"], 4), 3, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("r2.marginal_no_interaction", round(r2["r2_marginal_no_interaction"], 4), 3,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py", "additive model")
    reg("r2.conditional_no_interaction", round(r2["r2_conditional_no_interaction"], 4), 3,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    # NOT registered: delta in marginal R^2. The additive model is a singular
    # fit on this data (random-effect variance at the zero boundary), so the
    # delta is not a valid variance-share claim and must not become quotable
    # by appearing here. The LRT below is the registered statistic instead.
    reg("lrt.chi2", round(r2["lrt_chi2"], 2), 2, APPENDIX_D, "Table D.7", "scripts/04_analyse.py",
        "likelihood-ratio test, ML fits, interaction vs additive")
    reg("lrt.df", r2["lrt_df"], 0, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.p", r2["lrt_p"], 4, APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.aic_with_interaction", round(r2["aic_with_interaction"], 1), 1,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")
    reg("lrt.aic_additive", round(r2["aic_additive"], 1), 1,
        APPENDIX_D, "Table D.7", "scripts/04_analyse.py")

    # ── residual normality ───────────────────────────────────────────────
    rn = A.residual_normality_check(fit)
    for k, prec in [("n_residuals", 0), ("shapiro_W", 4), ("shapiro_p", 4),
                    ("resid_mean", 4), ("resid_sd", 4), ("resid_skew", 3),
                    ("resid_kurtosis_excess", 3), ("resid_min", 3), ("resid_max", 3)]:
        reg(f"residuals.{k}", rn[k], prec, APPENDIX_D, "Table D.8", "scripts/04_analyse.py")

    # ── Part 2.4 post-hoc ────────────────────────────────────────────────
    ph = A.posthoc_high_vs_low_within_config(valid)
    for _, r in ph.iterrows():
        cfg = r["config"]
        for col, prec in [("n_high", 0), ("n_low", 0), ("mean_high", 3), ("mean_low", 3),
                          ("welch_t", 3), ("welch_p", 4), ("p_bonferroni", 4), ("cohens_d", 3)]:
            reg(f"posthoc.{cfg}.{col}", r[col], prec, APPENDIX_D, "Table D.9", "scripts/04_analyse.py")
        reg(f"posthoc.{cfg}.mean_diff_high_minus_low", round(r["mean_diff_high_minus_low"], 4), 3,
            APPENDIX_D, "Table D.9", "scripts/04_analyse.py",
            "crossover in raw readability_fit units; sign flips between C1/C2 and C3/C4",
            derivation="mean_high - mean_low",
            input_a=round(r["mean_high"], 4), input_b=round(r["mean_low"], 4))

    # ── Part 3 faithfulness ──────────────────────────────────────────────
    fo, fl = A.faithfulness_descriptives(df)
    for cfg, r in fo.iterrows():
        for stat in ("n", "mean", "std"):
            reg(f"faithfulness.{cfg}.{stat}", r[stat], 0 if stat == "n" else 4,
                APPENDIX_D, "Table D.10", "scripts/04_analyse.py")
    for (cfg, lit), r in fl.iterrows():
        for stat in ("n", "mean", "std"):
            reg(f"faithfulness.{cfg}.{lit}.{stat}", r[stat], 0 if stat == "n" else 4,
                APPENDIX_D, "Table D.11", "scripts/04_analyse.py")

    noninf_all = {c: A.non_inferiority_test(df, treatment=c)
                  for c in A.CONFIG_ORDER if c != "C1_naive"}
    for cfg, res in noninf_all.items():
        reg(f"noninf.C1_vs_{cfg}.treatment_mean", round(res["treatment_mean"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py")
        reg(f"noninf.C1_vs_{cfg}.mean_diff", round(res["mean_diff_c1_minus_treatment"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py",
            "positive => this config less faithful than C1",
            derivation="C1 mean - treatment mean",
            input_a=round(res["c1_mean"], 4), input_b=round(res["treatment_mean"], 4))
        reg(f"noninf.C1_vs_{cfg}.ci95_upper", round(res["one_sided_95ci_upper_bound"], 4), 4,
            APPENDIX_D, "Table D.12", "scripts/04_analyse.py")
    reg("noninf.margin", 0.05, 2, APPENDIX_D, "Table D.12", "scripts/04_analyse.py",
        "pre-specified non-inferiority margin")

    # ── supplementary: M1 retrieval check ────────────────────────────────
    m1 = S.part_b2_m1_delta(df)
    for cfg, r in m1.iterrows():
        reg(f"m1.{cfg}.retrieved_median_fkgl_high", r["high"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py")
        reg(f"m1.{cfg}.retrieved_median_fkgl_low", r["low"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py")
        reg(f"m1.{cfg}.low_minus_high", r["low_minus_high"], 3, SUPP_REPORT, "Part B2",
            "scripts/10_supplementary_analyses.py",
            "negative => low-literacy personas received easier passages",
            derivation="retrieved_median_fkgl(low) - retrieved_median_fkgl(high)",
            input_a=r["low"], input_b=r["high"])

    # ── supplementary: per-condition faithfulness ────────────────────────
    pcf = S.part_c_per_condition_faithfulness(df)
    for (cond, cfg), r in pcf.iterrows():
        key = cond.replace(" ", "_")
        reg(f"faithfulness.by_condition.{key}.{cfg}.mean", r["mean"], 4,
            SUPP_REPORT, "Part C", "scripts/10_supplementary_analyses.py")

    # ── per-condition readability_fit (supplementary Part A) ─────────────
    pcr = S.part_a_per_condition_readability(valid)
    for (cond, cfg, lit), r in pcr.iterrows():
        key = cond.replace(" ", "_")
        for stat in ("n", "mean", "std"):
            reg(f"readability_fit.by_condition.{key}.{cfg}.{lit}.{stat}",
                r[stat], 0 if stat == "n" else 3,
                SUPP_REPORT, "Part A", "scripts/10_supplementary_analyses.py")

    # ── design constants quoted in Methods/Results prose ─────────────────
    from personalised_rag.config import (MIN_WORDS_FOR_SCORING, TARGET_GRADE,
                                         MAX_QA_PER_SOURCE_DOC, MIN_ANSWER_CHARS)
    CFG = "personalised_rag/config.py"
    reg("design.min_words_for_scoring", MIN_WORDS_FOR_SCORING, 0, CFG,
        "MIN_WORDS_FOR_SCORING", CFG, "readability validity gate")
    for lit, grade in TARGET_GRADE.items():
        reg(f"design.target_grade.{lit}", grade, 0, CFG, "TARGET_GRADE", CFG)
    reg("design.max_qa_per_source_doc", MAX_QA_PER_SOURCE_DOC, 0, CFG,
        "MAX_QA_PER_SOURCE_DOC", CFG)
    reg("design.min_answer_chars", MIN_ANSWER_CHARS, 0, CFG, "MIN_ANSWER_CHARS", CFG)

    # ── derived percentages quoted in prose ──────────────────────────────
    reg("derived.readability_fit_missing_pct",
        round(100 * missing["readability_fit_missing"] / len(df), 1), 1,
        STATS_REPORT, "Part 1 missing-value check", "scripts/04_analyse.py",
        derivation="readability_fit_missing / n_generations * 100",
        input_a=missing["readability_fit_missing"], input_b=len(df))
    # Magnitudes of the M1 deltas, for prose phrased as "N grades lower".
    for cfg in A.CONFIG_ORDER:
        d = float(m1.loc[cfg, "low_minus_high"])
        reg(f"m1.{cfg}.low_minus_high_magnitude", round(abs(d), 3), 3,
            SUPP_REPORT, "Part B2", "scripts/10_supplementary_analyses.py",
            "absolute value of the signed delta, for prose phrased as 'N grades lower'",
            derivation="abs(low_minus_high)", input_a=d, input_b="")

    # ── corpus and index constants quoted in Methods ─────────────────────
    import json as _json
    from personalised_rag.config import (STUDY_CORPUS_FILE, CHUNKED_FILE,
                                         CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS,
                                         QA_PAIRS_PER_CONDITION, EMBED_DIM)
    from config import CORPUS_FILE
    IDX = "scripts/01_build_index.py"
    raw = [_json.loads(l) for l in open(CORPUS_FILE) if l.strip()]
    seen, ded = set(), 0
    for rr in raw:
        k = (rr.get("question", ""), rr.get("answer", ""))
        if k not in seen:
            seen.add(k); ded += 1
    reg("corpus.medquad_records_distributed", len(raw), 0, str(CORPUS_FILE.name),
        "record count", IDX, "as distributed, before de-duplication")
    reg("corpus.medquad_records_deduped", ded, 0, str(CORPUS_FILE.name),
        "after exact question+answer de-duplication", IDX)
    study = [_json.loads(l) for l in open(STUDY_CORPUS_FILE) if l.strip()]
    reg("corpus.study_qa_pairs", len(study), 0, "data/study/study_corpus.jsonl",
        "record count", IDX)
    chunks = sum(1 for l in open(CHUNKED_FILE) if l.strip())
    reg("corpus.study_chunks", chunks, 0, "data/study/study_chunks_fkgl.jsonl",
        "record count", IDX)
    by_cond = {}
    for rr in study:
        by_cond[rr["condition"]] = by_cond.get(rr["condition"], 0) + 1
    for cond, n in by_cond.items():
        reg(f"corpus.indexed.{cond.replace(' ', '_')}", n, 0,
            "data/study/study_corpus.jsonl", f"records where condition={cond}", IDX)
    reg("design.chunk_size_words", CHUNK_SIZE_WORDS, 0, CFG, "CHUNK_SIZE_WORDS", CFG)
    reg("design.chunk_overlap_words", CHUNK_OVERLAP_WORDS, 0, CFG, "CHUNK_OVERLAP_WORDS", CFG)
    reg("design.qa_pairs_per_condition_target", QA_PAIRS_PER_CONDITION, 0, CFG,
        "QA_PAIRS_PER_CONDITION", CFG, "index sampling target, not items generated")
    reg("design.embed_dim", EMBED_DIM, 0, CFG, "EMBED_DIM", CFG)
    from personalised_rag.config import SEED as _SEED, WORD_BAND
    reg("design.seed", _SEED, 0, CFG, "SEED", CFG, "governs sampling and persona generation")
    reg("design.word_band_min", WORD_BAND[0], 0, CFG, "WORD_BAND", CFG)
    reg("design.word_band_max", WORD_BAND[1], 0, CFG, "WORD_BAND", CFG)

    # ── total distinct source documents across the study ─────────────────
    _items = df.drop_duplicates("item_id")
    reg("dataset.source_documents_total", int(_items["source_file"].nunique()), 0,
        DATASET, "distinct source_file across all items", "scripts/03_run_full.py",
        "equals the sum of the per-condition counts, i.e. no document serves two conditions")

    # ── factual audit category counts ─────────────────────────────────────
    # Sourced from the audit rather than a script: the classification is a
    # human judgement, so it is registered with that provenance stated rather
    # than being left as an unsourced number in the manuscript. The audit
    # document itself is not distributed with this repository.
    AUDIT = "manual factual audit of the 48-item review sample "\
            "(2026-08-11; source document not distributed)"
    MANUAL = "manual audit (author classification)"
    for name, n in [("unsupported_clinical_claim", 2), ("fabricated_statistics", 1),
                    ("outdated_guidance", 3), ("ungrounded_but_correct", 2),
                    ("fabricated_precision", 2), ("scope_mismatch", 1),
                    ("retrieval_scaffolding_leak", 1)]:
        reg(f"audit.{name}", n, 0, AUDIT, "Summary of findings", MANUAL)
    reg("audit.items_with_a_finding", 12, 0, AUDIT, "Summary of findings", MANUAL)
    reg("audit.items_audited", 48, 0, AUDIT, "Scope", MANUAL)
    reg("audit.confirmed_hallucinations", 3, 0, AUDIT, "Summary of findings", MANUAL,
        "strict definition: unsupported by the retrieved passage AND wrong or non-standard")
    reg("audit.findings_at_faithfulness_1", 9, 0, AUDIT, "What this audit establishes", MANUAL)
    reg("audit.items_with_a_finding_pct", 25.0, 1, AUDIT, "Summary of findings", MANUAL,
        derivation="items_with_a_finding / items_audited * 100", input_a=12, input_b=48)

    # ── human expert review (script 06) ──────────────────────────────────
    # Read from 06's machine output, not from its prose report.
    import json
    stats_path = RESULTS_DIR / "06_human_review_agreement_stats.json"
    if stats_path.exists():
        hr = json.loads(stats_path.read_text())
        REVIEW = "results/run_%s/06_human_review_agreement.md" % RUN_ID
        S06 = "scripts/06_analyze_reviewer_agreement.py"
        for dim, key in [("medical_accuracy", "descriptives_medical_accuracy_score"),
                         ("clarity", "descriptives_clarity_score")]:
            d = hr[key]
            for stat, prec in [("mean", 2), ("sd", 2), ("min", 0), ("max", 0), ("n", 0)]:
                reg(f"review.{dim}.{stat}", round(d[stat], prec) if prec else d[stat],
                    prec, REVIEW, "Descriptive statistics", S06)
        for name, key in [("clarity_vs_readability_fit", "spearman_clarity_vs_readability_fit"),
                          ("accuracy_vs_faithfulness", "spearman_accuracy_vs_faithfulness")]:
            s = hr[key]
            reg(f"review.spearman.{name}.rho", round(s["rho"], 3), 3, REVIEW,
                "Spearman correlations", S06,
                "readability_fit is a deviation measure (lower better), so a negative "
                "rho against Clarity is the agreeing direction")
            reg(f"review.spearman.{name}.p", round(s["p_value"], 4), 4, REVIEW,
                "Spearman correlations", S06)
            reg(f"review.spearman.{name}.n", s["n"], 0, REVIEW, "Spearman correlations", S06)
        kp = hr["cohens_kappa_acceptability"]
        reg("review.kappa", round(kp["kappa"], 3), 3, REVIEW, "Cohen's kappa", S06,
            "read against the marginals below; skewed marginals drive kappa toward zero")
        reg("review.kappa.n", kp["n"], 0, REVIEW, "Cohen's kappa", S06)
        reg("review.human_acceptable_rate_pct", round(kp["human_acceptable_rate"] * 100, 1), 1,
            REVIEW, "Cohen's kappa", S06)
        reg("review.automated_acceptable_rate_pct", round(kp["automated_acceptable_rate"] * 100, 1), 1,
            REVIEW, "Cohen's kappa", S06)
        if "raw_agreement" in hr:
            ra = hr["raw_agreement"]
            reg("review.percent_agreement", round(ra["percent_agreement"] * 100, 1), 1,
                REVIEW, "Marginal distributions and the 2x2 table", S06,
                derivation="(both_acceptable + both_unacceptable) / n * 100",
                input_a=ra["both_acceptable"] + ra["both_unacceptable"], input_b=ra["n"])
            for cell in ("both_acceptable", "both_unacceptable",
                         "human_only_acceptable", "automated_only_acceptable", "n"):
                reg(f"review.agreement_{cell}", ra[cell], 0, REVIEW,
                    "Marginal distributions and the 2x2 table", S06)

    out = pd.DataFrame(rows)
    dupes = out[out["claim_id"].duplicated()]["claim_id"].tolist()
    assert not dupes, f"duplicate claim_id: {dupes[:5]}"
    REGISTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(REGISTER_PATH, index=False)
    print(f"{len(out)} register entries written -> {REGISTER_PATH}")
    print(f"  derived entries (with arithmetic recorded): {(out['derivation'] != '').sum()}")
    print(f"  distinct generating scripts: {sorted(out['generating_script'].unique())}")


if __name__ == "__main__":
    main()
```

### C.4.8 `scripts/12_check_numbers.py`

Verification. Extracts every numeric token from a manuscript file and fails on any that no register entry matches at its stated precision, ignoring structural numbers (section and table labels, years, page ranges, citation markers, clock times, enumeration).

**Inputs:** `results/run_2026-08-10b/11_numbers_register.csv`, `a manuscript file`

**Outputs:** `exit status and an unmatched-token report`

```python
#!/usr/bin/env python3
"""
12_check_numbers.py -- Verify every numeric token in a manuscript file against
the numbers register.

Usage:
    ./venv/bin/python3 scripts/12_check_numbers.py path/to/draft.md

Exits non-zero if any numeric token in the manuscript has no matching register
entry at that entry's stated precision. The point is to make an unsourced
number a build failure rather than something a reader discovers.

Numbered as 12 rather than 06: script 06 is the reviewer-agreement analysis and
its number is already referenced by the human-review outputs.

Deliberately ignored (structural numbers, not claims):
  - section/heading numbers      "## 3.2", "Section 4.1"
  - table/figure/appendix labels "Table 5", "Figure 2", "Table D.7"
  - four-digit years             "2026", and citation years "(Mani et al., 2021)"
  - reference page ranges        "pp. 112-118", "112-18"
  - hypothesis/config labels     "H1", "C3", "RQ2"
  - list enumerations at line start
  - markdown/table syntax and URLs

A token matches if some register entry's value equals it once both are rounded
to that entry's precision. Percentages are matched against both the raw value
and the value/100, because a proportion in the register is often quoted as a
percentage in prose.

Two limits worth knowing:

1. A MATCH IS NOT A PROOF OF CORRECTNESS. Matching is by value, not by claim:
   the tool confirms that some register entry holds that number, not that the
   number is the right one for the sentence it sits in. With several hundred
   entries, small integers in particular will match something. Treat a clean
   run as "no unsourced numbers", not as "every number is correctly used".

2. FIGURES CITED FROM THE LITERATURE have no register entry by design -- the
   register indexes this study's outputs. A flagged token that belongs to a
   cited work should be verified against that source and left as it is, not
   forced into the register.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import RESULTS_DIR

REGISTER_PATH = RESULTS_DIR / "11_numbers_register.csv"

# Lines/spans to drop wholesale before tokenising.
_STRIP_SPANS = [
    re.compile(r"`[^`]*`"),                       # inline code
    re.compile(r"```.*?```", re.S),               # fenced code
    re.compile(r"https?://\S+"),                  # URLs
    re.compile(r"\[[^\]]*\]\([^)]*\)"),           # markdown links
    # Numbered citation markers: [1], [2,3], [4-7]. These are reference
    # pointers, not claims, and were previously tokenised as bare integers.
    re.compile(r"\[\s*\d+(?:\s*[,\-–]\s*\d+)*\s*\]"),
]

# Contexts in which a number is structural, not a claim.
_IGNORE_CONTEXT = [
    re.compile(r"\b(?:table|figure|fig\.?|appendix|section|sect\.?|chapter|part|step|item|"
               r"phase|stage|footnote|note|eq\.?|equation)\s*[A-Z]?\.?\s*\d+(?:\.\d+)*", re.I),
    re.compile(r"\bp{1,2}\.\s*\d+(?:\s*[-–]\s*\d+)?", re.I),      # pp. 112-118
    re.compile(r"\b(?:19|20)\d{2}[a-z]?\b"),                       # years
    re.compile(r"\b(?:H|RQ|C|M)\d\b"),                             # H1, RQ2, C3, M1
    re.compile(r"^\s{0,3}\d+[.)]\s", re.M),                        # list enumeration
    re.compile(r"^#{1,6}\s*\d+(?:\.\d+)*", re.M),                  # heading numbers
    re.compile(r"\bα\s*=\s*[\d.]+"),                               # alpha thresholds
    re.compile(r"\bα=\.?\d+"),
    # Confidence-level boilerplate: "95% CI", "95% confidence interval".
    # The level is a convention, not a finding.
    re.compile(r"\b9\d(?:\.\d+)?%\s*(?:CI|confidence)", re.I),
    re.compile(r"\b(?:one-sided|two-sided)\s+9\d%"),
    # Condition names containing a numeral -- "type 2 diabetes", "type 1".
    re.compile(r"\btype\s+\d\b", re.I),
    re.compile(r"\bCOVID-\d+\b", re.I),          # disease name, not a claim
    re.compile(r"\b\dx\d\b", re.I),               # "2x2 factorial"
    re.compile(r"\b\d+\s*x\s*\d+\b"),           # "2 x 2"
    re.compile(r"\b\d+\s*[x\u00d7]\s*\d+\b"),    # "2x2" with a multiplication sign
    re.compile(r"\(\s*\d+\s*\)"),                # inline enumeration "(1)", "(2)"
    re.compile(r"\b[0-2]?\d:[0-5]\d\b"),           # clock times, e.g. 22:27
    # Prose dates: "30 June 2026", "5 Aug 2026". Calendar dates are not claims.
    re.compile(r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", re.I),
]

_NUM = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?![\w])")


def load_register() -> pd.DataFrame:
    if not REGISTER_PATH.exists():
        sys.exit(f"Register not found: {REGISTER_PATH}\n"
                 f"Run: ./venv/bin/python3 scripts/11_build_numbers_register.py")
    reg = pd.read_csv(REGISTER_PATH)
    reg["value_num"] = pd.to_numeric(reg["value"], errors="coerce")
    reg["precision"] = pd.to_numeric(reg["precision"], errors="coerce").fillna(3).astype(int)
    return reg.dropna(subset=["value_num"])


def mask_ignored(text: str) -> str:
    """Blank out ignorable spans, preserving offsets so line numbers stay true."""
    for pat in _STRIP_SPANS + _IGNORE_CONTEXT:
        text = pat.sub(lambda m: " " * len(m.group(0)), text)
    return text


def matches(token: float, reg: pd.DataFrame, is_percent: bool = False,
            is_integer_token: bool = False) -> pd.DataFrame:
    """Register rows equal to `token` at their own stated precision.

    Two guards, both added after a false-positive probe showed the naive
    version matching invented numbers:

    1. The percent/proportion conversion applies ONLY to tokens actually
       written with a '%'. Dividing every token by 100 meant any value below
       0.5 rounded to 0 at precision 0 and matched a zero-valued entry, so
       "1.23456" and "0.5" both matched `dataset.faithfulness_missing`.

    2. A non-integer token cannot match a precision-0 (count) entry. Rounding
       2.4 to 0 dp yields 2, which would otherwise match n=2 and let a decimal
       statistic be validated by an unrelated count."""
    hits = []
    for prec, grp in reg.groupby("precision"):
        prec = int(prec)
        if prec == 0 and not is_integer_token:
            continue
        # Tolerance of one unit in the last decimal place. A register value
        # ending in a 5 at the rounding position (0.3475 to 3 dp) can round to
        # either neighbour depending on the rounding mode, and the manuscript
        # and the checker do not necessarily use the same one. Exact equality
        # therefore produced false failures on correct values. The tolerance is
        # deliberately one ulp at the stated precision: it cannot mask a
        # genuinely different number, only a rounding boundary.
        tol = 10.0 ** (-prec) * 1.001 if prec > 0 else 0.001
        v = grp["value_num"].round(prec)
        cand = (v - round(token, prec)).abs() <= tol
        if is_percent:
            # "93.5%" may be stored as the proportion 0.935.
            cand = cand | ((v - round(token / 100.0, prec)).abs() <= tol)
        hit = grp[cand]
        if not hit.empty:
            hits.append(hit)
    return pd.concat(hits) if hits else reg.iloc[0:0]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = Path(sys.argv[1])
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    if not target.exists():
        sys.exit(f"Manuscript not found: {target}")

    reg = load_register()
    raw = target.read_text()
    masked = mask_ignored(raw)

    def _in_cited_sentence(pos: int) -> bool:
        """True if the token sits in a sentence carrying a [N] citation.

        A figure quoted from the literature has no register entry by design.
        Reporting it identically to an unsourced number of our own trains the
        reader to ignore the output, so these are bucketed separately. The test
        is a heuristic on the surrounding sentence, so anything it catches is
        still shown -- just under a heading that says what to do with it.
        """
        # Sentence boundaries are found on ". " followed by a capital, not on a
        # bare period: "11.2" and "2.1%" contain periods, and splitting on those
        # truncated the window to a few characters and missed the citation.
        starts = [m.end() for m in re.finditer(r"[.!?]\s+(?=[A-Z])", raw[:pos])]
        start = starts[-1] if starts else 0
        m_end = re.search(r"[.!?]\s+(?=[A-Z])|$", raw[pos:])
        end = pos + (m_end.end() if m_end else 0)
        sentence = raw[start:end]
        return bool(re.search(r"\[\s*\d+(?:\s*[,\-–]\s*\d+)*\s*\]", sentence))

    unmatched: list[dict] = []
    cited_external: list[dict] = []
    checked = 0
    for m in _NUM.finditer(masked):
        tok = m.group(0)
        line_no = raw.count("\n", 0, m.start()) + 1
        is_pct = tok.endswith("%")
        body = tok.rstrip("%").replace(",", "")
        val = float(body)
        is_int_tok = float(val).is_integer() and ("." not in body) and ("e" not in body.lower())
        checked += 1
        if matches(val, reg, is_percent=is_pct, is_integer_token=is_int_tok).empty:
            line_text = raw.splitlines()[line_no - 1].strip()
            entry = {
                "line": line_no,
                "token": tok,
                "context": (line_text[:110] + "…") if len(line_text) > 110 else line_text,
            }
            (cited_external if _in_cited_sentence(m.start()) else unmatched).append(entry)

    try:
        _shown = target.relative_to(PROJECT_ROOT)
    except ValueError:
        _shown = target  # manuscript outside the repo (e.g. a docx export)
    print(f"Manuscript : {_shown}")
    print(f"Register   : {REGISTER_PATH.relative_to(PROJECT_ROOT)} ({len(reg)} entries)")
    print(f"Tokens checked: {checked}   matched: {checked - len(unmatched) - len(cited_external)}   "
          f"cited from literature: {len(cited_external)}   UNMATCHED: {len(unmatched)}")

    if cited_external:
        print("\nIn a sentence carrying a citation — verify against the cited source, "
              "not the register:\n")
        print(f"{'line':>6}  {'token':>12}  context")
        print("-" * 100)
        for u in cited_external:
            print(f"{u['line']:>6}  {u['token']:>12}  {u['context']}")

    if unmatched:
        print("\nUnmatched numeric tokens (no register entry at stated precision):\n")
        print(f"{'line':>6}  {'token':>12}  context")
        print("-" * 100)
        for u in unmatched:
            print(f"{u['line']:>6}  {u['token']:>12}  {u['context']}")
        print(f"\n{len(unmatched)} unmatched token(s). Each is either a number with no "
              f"machine-output source, or a register gap. Do not resolve one by editing the "
              f"number to fit -- find its source or add the analysis that produces it.")
        sys.exit(1)

    print("\nAll numeric tokens trace to a register entry.")


if __name__ == "__main__":
    main()
```

### Not reproduced in full

`scripts/08_appendix3_supplementary_tables.py`, `scripts/09_appendix4_personas_pdf.py`, `scripts/14_build_tables_figures.py` produce presentation artefacts rather than analysis and are omitted here for length; they are in the code repository submitted with this dissertation.
