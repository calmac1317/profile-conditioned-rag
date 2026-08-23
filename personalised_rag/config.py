"""
Central configuration for the profile-conditioned RAG experiment.

Design choices that get defended in the viva live here as comments, next to the
constant they explain, so the reasoning travels with the number.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent  # ~/RAG_local

# Loaded once here so every module that imports personalised_rag.config (i.e.
# everything) has OPENAI_API_KEY available, without each script/module having
# to remember to call load_dotenv() itself.
load_dotenv(PROJECT_ROOT / ".env")

# The 5 study conditions and their focus-string keyword matchers already live in
# the project-root config.py (chosen by data_quality_check.py on 2026-06-27).
# Reuse that as the single source of truth instead of redefining it here.
sys.path.insert(0, str(PROJECT_ROOT))
from config import CONDITIONS, CONDITION_KEYWORDS  # noqa: E402

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ── OpenAI models ────────────────────────────────────────────────────────────
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
GENERATE_MODEL = "gpt-4o-mini"

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_RETRIEVE = 20  # candidate pool size before rerank (semantic relevance)
TOP_K_FINAL = 5      # passed to the generator, after rerank (or plain top-5 if OFF)

# ── Reranker (the core contribution) ─────────────────────────────────────────
# score = ALPHA * sim_norm + (1 - ALPHA) * (1 - min(|fkgl_doc - target|/MAX_DEV, 1))
# ALPHA is fixed a priori at 0.5 (equal weight to relevance and readability fit).
# It is NOT tuned against pilot or full-run outcomes: tuning it on the same data
# used to test H1 would let the reranker's weighting be chosen by the result it's
# supposed to produce, invalidating the significance tests downstream. Exposed as
# a constant, not a CLI flag, so a later sensitivity sweep is an explicit,
# separately-reported analysis rather than something that silently drifted.
ALPHA = 0.5
# MAX_DEV caps how much a single grade-level gap can dominate the score; beyond an
# 8-grade deviation, further distance no longer differentiates candidates (the
# document is already unusably mismatched, so extra deviation carries no extra
# information for ranking purposes).
MAX_DEV = 8.0

# ── Chunking (index build) ───────────────────────────────────────────────────
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50

# ── Generation controls ───────────────────────────────────────────────────────
TEMPERATURE = 0.0  # deterministic: removes sampling noise as a confound
# Word band is enforced via prompt instruction and logged (word_count) as a check,
# not hard-truncated: readability formulas are sentence/length-sensitive, so an
# uncontrolled length difference between configs would masquerade as a
# readability effect. See MIN_WORDS_FOR_SCORING for the complementary validity
# gate applied at scoring time.
WORD_BAND = (150, 200)

# Below 100 words, FKGL/Dale-Chall/Gunning Fog are unstable (too few sentences for
# the syllable/sentence-length statistics to be meaningful) — Mani et al. (2021)
# excluded sub-100-word materials from readability scoring for the same reason.
# Outputs under this threshold are still generated and logged, just excluded from
# readability aggregation (word_count is retained so the exclusion is auditable).
MIN_WORDS_FOR_SCORING = 100

# `hit` = within this many grades of the persona's target (interpretable binary
# secondary figure alongside the continuous readability_fit).
HIT_TOLERANCE_GRADES = 1.0

# ── Personas ──────────────────────────────────────────────────────────────────
# Binary (not the project-root config's 3-level low/medium/high) because the
# study's target-grade protocol is defined for exactly two literacy anchors:
# AMA/NIH's grade-6 recommendation for patient materials, and grade-12 as the
# "educated lay adult" ceiling. A third "medium" level has no equivalently
# citable target grade, so it is out of scope for this study (frozen scope).
LITERACY_LEVELS = ["low", "high"]
TARGET_GRADE = {"low": 6, "high": 12}
COMORBIDITY_LEVELS = ["none", "one_or_more"]

# ── Study-specific data artifacts ────────────────────────────────────────────
# Deliberately separate from the project-root config's full-corpus artifacts
# (data/medquad_records.jsonl, data/faiss_index/) so this pipeline never
# overwrites the already-passing smoke test's index.
STUDY_DATA = PROJECT_ROOT / "data" / "study"
STUDY_CORPUS_FILE = STUDY_DATA / "study_corpus.jsonl"       # 5-condition filtered QA pairs
CHUNKED_FILE = STUDY_DATA / "study_chunks_fkgl.jsonl"        # chunked + FKGL-scored
PERSONAS_FILE = STUDY_DATA / "personas.json"

FAISS_DIR = PROJECT_ROOT / "data" / "faiss_index_study"
FAISS_FILE = FAISS_DIR / "index.faiss"
FAISS_META = FAISS_DIR / "metadata.json"

# ── Run outputs ──────────────────────────────────────────────────────────────
# Outputs are namespaced by RUN_ID rather than written to a single shared
# results/study/ directory. That shared directory is exactly how the 9 Aug
# data survived a config fix and reached the pre-submission audit: the corpus
# code was patched at 22:27 but full_results.csv, written at 16:56, was never
# regenerated, and nothing in the layout made the staleness visible. A new run
# now gets a new directory, so superseded outputs cannot masquerade as current
# ones. Bump RUN_ID when re-running; archived runs live in results/archive/.
#
# Generated files carry the number of the script that writes them (03_, 04_,
# ...), so a filename states its own provenance and any file WITHOUT a numeric
# prefix is hand-authored.
# Bumped from "2026-08-10" after the clinical reviewer flagged sample_012
# ("Thyroid Diseases", an umbrella topic, in the hypothyroidism bucket). That
# check also surfaced that 10 of 20 type 2 diabetes items were complication
# content. Both fixed in config.py's CONDITION_EXCLUDE_KEYWORDS; the earlier
# run is archived at results/archive/run_2026-08-10a_precondition_fix/.
RUN_ID = "2026-08-10b"
RESULTS_DIR = PROJECT_ROOT / "results" / f"run_{RUN_ID}"
ARCHIVE_DIR = PROJECT_ROOT / "results" / "archive"
WRITEUP_DIR = PROJECT_ROOT / "writeup"

PILOT_CSV = RESULTS_DIR / "02_pilot_results.csv"
FULL_RESULTS_CSV = RESULTS_DIR / "03_full_results.csv"
FULL_RUN_ERROR_LOG = RESULTS_DIR / "03_full_run_errors.log"

# ── Corpus sampling (index build) ────────────────────────────────────────────
# Target ~40 QA pairs per condition (4 conditions, ~160 total) so H3's
# condition x configuration interaction test isn't confounded by unequal
# per-condition sample sizes. Two of the four conditions fall slightly short
# of 40 once correctly matched (hypothyroidism ~39, heart failure ~36) --
# stratified_sample() takes what's available and prints a WARNING rather
# than failing; see config.py's CONDITIONS comment for why osteoarthritis
# was dropped rather than force a 5th, thinner or still-contaminated,
# condition.
QA_PAIRS_PER_CONDITION = 40

# ── Pilot / full run sizing ──────────────────────────────────────────────────
# Pilot: 1 item per (condition x literacy x comorbidity) cell = N_CELLS items
# (16 with 4 conditions, was 20 with the original 5 -- see CONDITIONS comment
# above for why osteoarthritis was dropped on 5 Aug 2026).
# Full run: 5 items per cell = 16 conditions-cells x 5 = 80 items x 4 configs
# = 320 generations (was 100 items / 400 generations under 5 conditions).
# Original sizing set for the 28 July reviewer deadline (~90-120 min at the
# pilot's observed ~19s/generation, vs 4+ hours for the originally-planned
# 10/cell x 800-generation run) -- deliberately smaller than the original
# full-corpus-scale plan, not a placeholder. Re-run after the 5 Aug corpus
# fix keeps the same per-cell density (5/cell), just fewer cells.
N_CELLS = len(CONDITIONS) * len(LITERACY_LEVELS) * len(COMORBIDITY_LEVELS)  # 20
PILOT_ITEMS_PER_CELL = 1
FULL_ITEMS_PER_CELL = 5

# ── Item-independence and answer-quality gates (added 10 Aug 2026) ───────────
# Both added after the pre-submission verification audit
# (results/study/audit_2026-08-10.md) found two defects in the 9 Aug run.
#
# MAX_QA_PER_SOURCE_DOC: MedQuAD stores several QA pairs per source document,
# and the unconstrained sample drew heavily from whichever documents happened
# to be QA-rich. In the 9 Aug run the heart-failure bucket was 20 items drawn
# from just 3 documents -- 11 of them from a single XML (0000034.xml) -- and
# hypothyroidism was 9 items from 2 documents. Items sharing a source document
# share retrieved chunks and share the source text's reading level, so their
# readability_fit values are correlated; treating them as independent items
# understates the standard errors and, worse, turns any per-condition contrast
# into a document effect wearing a condition label. In the 9 Aug run the
# heart-failure bucket was the extreme case: 20 items from 3 documents, 11 of
# them from one XML. That condition was replaced by hepatitis on 10 Aug (see
# config.py's CONDITIONS comment for the evidence and the re-screening);
# hepatitis supplies 32 items across 14 documents at this cap, so all four
# conditions now reach the full 20 items and the design stays balanced at
# 80 items / 320 generations.
#
# select_items_by_condition() still takes what's available and WARNs rather
# than failing (same handling as stratified_sample()), and personas.py can
# size a condition's persona pool to an item count below n_per_cell. Both
# paths are retained deliberately: they are what surfaced the heart-failure
# ceiling instead of silently rebalancing around it, and any future condition
# change gets the same warning rather than a crash.
MAX_QA_PER_SOURCE_DOC = 3

# MIN_ANSWER_CHARS: the 9 Aug study corpus contained gold answers that are not
# answerable content -- most starkly qa_id 127, whose entire answer was
# "More detailed information on heart failure is available at
# http://www.nhlbi.nih.gov/health/dci" (94 chars), plus several 61-157 char
# fragments. Faithfulness and readability_fit computed against a URL pointer
# are meaningless, and 5 of the 80 sampled items were affected. 200 chars sits
# well below the corpus median answer length (~1,470 chars) so it removes
# stubs without trimming legitimately short answers.
MIN_ANSWER_CHARS = 200

# ── The 2x2 factorial configs ────────────────────────────────────────────────
CONFIGS = {
    "C1_naive": {"retrieval_conditioning": False, "prompt_conditioning": False},
    "C2_retrieval_only": {"retrieval_conditioning": True, "prompt_conditioning": False},
    "C3_prompt_only": {"retrieval_conditioning": False, "prompt_conditioning": True},
    "C4_combined": {"retrieval_conditioning": True, "prompt_conditioning": True},
}

for _dir in (STUDY_DATA, FAISS_DIR, RESULTS_DIR, ARCHIVE_DIR, WRITEUP_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
