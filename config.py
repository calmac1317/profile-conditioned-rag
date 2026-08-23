"""
Central configuration for the RAG project.
All paths and hyperparameters live here so scripts don't hard-code them.
"""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

MEDQUAD_DIR = DATA / "MedQuAD"
CORPUS_FILE = DATA / "medquad_records.jsonl"
CHUNKED_FILE = DATA / "medquad_records_chunked.jsonl"
FAISS_DIR = DATA / "faiss_index"
FAISS_FILE = FAISS_DIR / "index.faiss"
FAISS_META = FAISS_DIR / "metadata.json"
CURATED_QA = DATA / "curated_qa.jsonl"
READABILITY_FILE = DATA / "readability_scores.jsonl"
PERSONAS_FILE = DATA / "personas.jsonl"
CLEF_FILE = DATA / "clef_queries.jsonl"

# ── Four study conditions ──────────────────────────────────────────────────────
# Reduced from the original 5 to 4 on 5 Aug 2026 after discovering the original
# CONDITION_KEYWORDS below (see git history) used naive substring matching that
# pulled unrelated conditions into several buckets -- "thyroid" matched inside
# "parathyroid"/"hyperthyroidism", "arthritis" matched rheumatoid/psoriatic/
# reactive/juvenile-idiopathic arthritis, "renal" matched inside "adrenal".
# Human expert review (Cohen's kappa / Spearman validation sample) surfaced
# this via a cluster of automated faithfulness=1.0-but-human-score-very-low
# disagreements that turned out to be off-condition answers, not model errors.
#
# Osteoarthritis, once correctly matched, has only ~14 genuinely on-topic
# MedQuAD records (need ~40 for the balanced design). Checked 7 alternative
# conditions (hypertension, osteoporosis, COPD, psoriasis, rheumatoid
# arthritis, migraine, epilepsy) and none clear 40 cleanly either -- MedQuAD's
# rare/genetic-disease-heavy sourcing (via GARD) means only chronic kidney
# disease and type 2 diabetes have deep, clean coverage at scale. Dropped
# osteoarthritis rather than force an unbalanced or still-contaminated 5th
# condition. Confirmed with supervisor (Alpana Kumari) before this change.
#
# 10 Aug 2026 -- heart failure REPLACED BY hepatitis. The pre-submission
# verification audit found that heart
# failure, though it has 36 condition-matched records, draws them from only
# FIVE source documents in the whole corpus -- and the 9 Aug run's 20 heart
# failure items came from just 3 documents, 11 of them from a single XML
# (0000034.xml). MedQuAD stores many QA pairs per document, so record counts
# had been masking document concentration. Items sharing a document share
# retrieved chunks and share the source text's reading level, so any
# per-condition contrast for heart failure was a document effect wearing a
# condition label. Under the new MAX_QA_PER_SOURCE_DOC=3 cap heart failure
# tops out at 11 items and no reseeding changes that.
#
# Hepatitis was re-screened against the cap-aware criterion (>=7 clean source
# documents, not the >=40 records bar used in the August screening, which is
# why it was not among the seven alternatives checked then). It yields 63
# records across 14 documents -- 32 items at the 3/document cap, comfortably
# over the 20 needed. All 14 distinct hepatitis foci in the full 16,359-record
# corpus were listed and inspected: every one is genuinely hepatitis (A/B/C,
# autoimmune, nonalcoholic steatohepatitis, viral overview), so unlike every
# other candidate it needs no exclude-keywords at all. Zero clash with the
# other three buckets. Its NIDDK "What I need to know about..." patient-
# education material is also the same publisher and register as the CKD,
# type 2 diabetes and hypothyroidism items; heart failure (NHLBI/SeniorHealth)
# was the outlier. Chronic hepatitis B/C is a self-managed chronic condition
# with a documented health-literacy burden, so the research framing holds.
#
# Every other candidate re-screened on 10 Aug failed on rare-disease
# contamination, the same failure mode as the original osteoarthritis issue:
# gout's 9 documents are 7x "Aicardi-Goutieres syndrome"; "parkinson" matches
# Wolff-Parkinson-White (a cardiac condition); epilepsy's 41 documents are
# dominated by GARD entries such as "Alopecia epilepsy oligophrenia syndrome
# of Moynahan"; stroke pulls in MELAS; cirrhosis pulls in "Berry aneurysm,
# cirrhosis, pulmonary emphysema". Dementia has 24 documents but a
# GARD-heavy tail and a caregiving-oriented lead document, which breaks the
# patient-persona model.
#
# Sequencing note: unlike the 5 Aug osteoarthritis change, which was agreed
# with the supervisor (Alpana Kumari) in advance, this swap was made first on
# the audit evidence above and the supervisor informed after the fact. She is
# aware of both the hepatitis substitution and the earlier osteoarthritis
# removal as of 10 Aug 2026.
CONDITIONS = [
    "chronic kidney disease",
    "type 2 diabetes",
    "hypothyroidism",
    "hepatitis",
]

# Matching logic (see match_condition() in scripts/01_build_index.py):
#   a record's `focus` field matches a condition if it contains ANY of that
#   condition's include-substrings, contains NONE of its exclude-substrings,
#   OR the whole (stripped, lowercased) focus string exactly equals one of
#   its CONDITION_EXACT_KEYWORDS entries.
# Every pattern below was validated against the full 16,407-record corpus
# before adoption. On-topic counts as of the 10 Aug 2026 run, after both the
# 9 Aug rare-syndrome exclusions (see CONDITION_EXCLUDE_KEYWORDS below) and
# the MIN_ANSWER_CHARS=200 answer-quality gate: chronic kidney disease 147,
# type 2 diabetes 160, hypothyroidism 36, hepatitis 63. Only hypothyroidism
# now falls short of the 40/condition index target and is taken as-is -- see
# stratified_sample()'s WARNING-and-take-what's-available handling. What
# matters for item selection is distinct source documents, not record count:
# see MAX_QA_PER_SOURCE_DOC in personalised_rag/config.py.
# Historic counts: pre-9-Aug-patch 157/204/39/36 (CKD/T2D/hypothyroidism/
# heart failure); post-patch, pre-quality-gate 154/161/37/36.
CONDITION_KEYWORDS = {
    "chronic kidney disease": ["kidney disease"],
    "type 2 diabetes":        ["diabet"],
    "hypothyroidism":         ["hypothyroid", "hashimoto", "thyroid disease"],
    # "hepatitis" as a bare substring is already exact: all 14 distinct
    # hepatitis foci in the corpus are on-topic (it also correctly picks up
    # "steatohepatitis"), so no exclude-keywords are needed below.
    "hepatitis":              ["hepatitis"],
}

# A record matching an include-keyword above is DROPPED if its focus also
# contains any of these (case-insensitive substrings). Empty list = no
# exclusions needed for that condition.
#
# The "retinitis pigmentosa" / "duplication of mitochondrial" / "epiphyseal
# dysplasia" / "ectodermal dysplasia" entries below were added on 9 Aug 2026
# after the post-rerun hallucination audit + human review (reviewer R1) surfaced
# 5 residual mislabeled records (4 distinct foci) that survived the original
# fix: rare GARD-sourced compound-syndrome names that list the target
# condition as one of several symptoms rather than being that condition --
# e.g. "Muscular atrophy ataxia retinitis pigmentosa and diabetes mellitus"
# matched "diabet" but is not type 2 diabetes. Confirmed via a full scan of
# the corrected 155-record study corpus, not just the 48-item review sample.
# Each exclusion below is a distinctive multi-word phrase from one specific
# confirmed-bad focus, not a general pattern -- deliberately narrow so it
# can't silently exclude legitimate future content.
#
# 10 Aug 2026 (second pass) -- two further classes of mismatch, both found by
# reading the actual sampled items rather than the keyword list. Neither is a
# rare-disease case; both are records that are genuinely ABOUT the organ system
# but are not about the condition the bucket is named for.
#
# (i) UMBRELLA TOPICS. MedlinePlus carries general "<organ> Diseases" landing
#     pages covering every disease of that system. "Thyroid Diseases" spans
#     hyperthyroidism, hypothyroidism, goitre, nodules and thyroid cancer, so
#     it is not a hypothyroidism document -- the clinical reviewer flagged this
#     on sample_012. "Kidney Diseases" is the same pattern for CKD (latent: in
#     the corpus but not sampled in the 10 Aug run). Excluded by exact plural
#     phrase so the singular, on-topic "<condition> disease" foci are untouched.
#
# (ii) COMPLICATION CONTENT in the type 2 diabetes bucket. "diabet" as an
#      include-substring pulls in documents about the COMPLICATIONS of diabetes
#      -- retinopathy, neuropathy, diabetic heart disease, diabetic foot,
#      sexual/urologic problems -- which are about the eye, nerve, heart or
#      kidney, not about type 2 diabetes itself. In the 10 Aug run this was
#      10 of the 20 sampled T2D items, i.e. half the bucket, so any
#      per-condition claim for "type 2 diabetes" was substantially a claim
#      about complication literature. Flagged in the August audit and not acted
#      on until now.
#
#      Excluding these leaves 103 records across 28 documents (54 items at the
#      3-per-document cap), comfortably above the 20 needed, so the balanced
#      design survives. The "Prevent diabetes problems: Keep your X healthy"
#      documents are deliberately KEPT: they are type 2 diabetes
#      self-management guidance aimed at the patient, not disease-specific
#      complication literature.
CONDITION_EXCLUDE_KEYWORDS = {
    "chronic kidney disease": [
        "kidney diseases",  # MedlinePlus umbrella topic -- see (i) above
    ],
    "type 2 diabetes": [
        "type 1", "insipidus", "neonatal", "maturity-onset", "gestational",
        "mastopathy", "maternally inherited", "monogenic", "brittle",
        "retinitis pigmentosa", "duplication of mitochondrial", "epiphyseal dysplasia",
        # Found 10 Aug when the corrected sample surfaced it: "Alaninuria with
        # microcephaly, dwarfism, enamel hypoplasia and diabetes mellitus" is a
        # rare compound syndrome listing diabetes as one feature among several,
        # the same pattern as the three exclusions above it. A full re-sweep of
        # all four buckets for compound-syndrome foci found no others: the only
        # remaining hits, "Autosomal recessive polycystic kidney disease" and
        # "Hashimoto's syndrome", genuinely ARE the condition they are filed
        # under and are deliberately kept.
        "alaninuria",
        # Complication content -- see (ii) above.
        "retinopath", "neuropath", "nerve", "diabetic heart", "heart disease",
        "diabetic foot", "sexual and urologic", "eye problem", "kidney problem",
    ],
    "hypothyroidism": [
        "hyper", "parathyroid", "cancer", "transport defect", "encephalitis",
        "ectodermal dysplasia",
        "thyroid diseases",  # MedlinePlus umbrella topic -- see (i) above
    ],
    "hepatitis": [],  # verified unnecessary: all 14 corpus foci are on-topic
}

# Exact-focus matches (whole `focus` string, case-insensitive, not a
# substring): used where a substring keyword would be too broad but the
# plain, unqualified term is still genuinely on-topic -- e.g. bare
# "Cardiomyopathy" is heart-failure-relevant, but "familial hypertrophic
# cardiomyopathy" and similar named genetic syndromes are not, and there's
# no single exclude-substring that cleanly separates them.
CONDITION_EXACT_KEYWORDS = {
    "chronic kidney disease": [],
    "type 2 diabetes": [],
    "hypothyroidism": [],
    "hepatitis": [],
}

# ── OpenAI ───────────────────────────────────────────────────────────────────
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
GENERATE_MODEL = "gpt-4o-mini"

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 5
CHUNK_SIZE = 300      # words per chunk
CHUNK_OVERLAP = 50    # words

# ── Personas / literacy levels ────────────────────────────────────────────────
LITERACY_LEVELS = ["low", "medium", "high"]
