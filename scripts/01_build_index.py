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
