#!/usr/bin/env python3
"""
13_build_appendix_c.py -- Generate Appendix C (analysis code) from the scripts
themselves.

The previous Appendix C was hand-maintained and claimed that
`scripts/04_analyse.py` alone produced the full analysis reported in the
Results chapter. That stopped being true as the pipeline grew, and nothing
caused the document to notice. Generating it from the pipeline definition
below means the appendix cannot drift from the code it documents: add a stage
here and the appendix gains it on the next run.

Embedded source is read from the files at generation time, so the code shown is
by construction the code that ran.

Writes results/run_<RUN_ID>/13_appendix_C_analysis_code.md.

Run from the project root: ./venv/bin/python3 scripts/13_build_appendix_c.py
"""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import RESULTS_DIR, RUN_ID, SEED

OUT = RESULTS_DIR / "13_appendix_C_analysis_code.md"

# Ordered pipeline definition. Each stage: script, role, inputs, outputs.
# `embed` controls whether the full source is reproduced; diagnostics and
# one-off utilities are listed but not printed in full, to keep the appendix
# readable.
PIPELINE = [
    {
        "script": "scripts/01_build_index.py",
        "role": "Corpus construction and retrieval index. Parses MedQuAD, removes "
                "exact duplicates, assigns each record to a study condition via the "
                "include/exclude/exact keyword rules in config.py, applies the "
                "answer-quality gate, samples per condition, chunks and FKGL-scores "
                "the text, embeds it and builds the FAISS index.",
        "inputs": ["data/medquad_records.jsonl", "config.py (condition matching rules)"],
        "outputs": ["data/study/study_corpus.jsonl",
                    "data/study/study_chunks_fkgl.jsonl",
                    "data/faiss_index_study/"],
        "embed": True,
    },
    {
        "script": "scripts/03_run_full.py",
        "role": "Experimental run. Selects items under the per-document cap, sizes "
                "and persists the persona pool to match, then generates one output "
                "per (item, configuration) pair and evaluates each for readability "
                "and faithfulness. Resumable: completed pairs are skipped on restart.",
        "inputs": ["data/study/study_corpus.jsonl", "data/faiss_index_study/",
                   "personalised_rag/item_selection.py", "personalised_rag/personas.py",
                   "personalised_rag/pipeline.py", "personalised_rag/evaluate.py"],
        "outputs": [f"results/run_{RUN_ID}/03_full_results.csv",
                    "data/study/personas.json"],
        "embed": True,
    },
    {
        "script": "scripts/04_analyse.py",
        "role": "Primary statistical analysis. Data checks and descriptives; Friedman "
                "omnibus; pairwise Wilcoxon signed-rank with Bonferroni correction; "
                "mixed-effects regression with a random intercept per item, marginal "
                "and conditional R-squared, and a likelihood-ratio test for the "
                "interaction; residual normality; post-hoc literacy contrasts; "
                "faithfulness descriptives and one-sided non-inferiority tests.",
        "inputs": [f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": [f"results/run_{RUN_ID}/04_statistical_analysis_report.md",
                    f"results/run_{RUN_ID}/04_appendix_D_statistical_results.md"],
        "embed": True,
    },
    {
        "script": "scripts/05_generate_reviewer_sample.py",
        "role": "Draws the stratified human-review sample across configuration x "
                "health literacy x condition, and writes the blank scoring workbook "
                "issued to the clinical reviewer.",
        "inputs": [f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": ["data/study/reviewer_sample_48.csv",
                    "data/study/Reviewer_Scoring_Template.xlsx"],
        "embed": True,
    },
    {
        "script": "scripts/06_analyze_reviewer_agreement.py",
        "role": "Human-review agreement analysis. Descriptives for both reviewer "
                "scales, Spearman correlations against the automated measures, raw "
                "percentage agreement, the acceptability 2x2 with both raters' "
                "marginals, and Cohen's kappa.",
        "inputs": ["data/study/reviewer_R1_scored_pass3.xlsx",
                   f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": [f"results/run_{RUN_ID}/06_human_review_agreement.md",
                    f"results/run_{RUN_ID}/06_per_item_agreement.csv",
                    f"results/run_{RUN_ID}/06_human_review_agreement_stats.json"],
        "embed": True,
    },
    {
        "script": "scripts/10_supplementary_analyses.py",
        "role": "Analyses reported in the Results chapter that previously had no "
                "committed script: per-condition readability fit by configuration and "
                "literacy, source-document spread per condition, the M1 retrieval "
                "manipulation check, per-condition faithfulness, and the realised "
                "human-review sampling allocation.",
        "inputs": [f"results/run_{RUN_ID}/03_full_results.csv",
                   "data/study/reviewer_sample_48.csv"],
        "outputs": [f"results/run_{RUN_ID}/10_supplementary_analyses.md"],
        "embed": True,
    },
    {
        "script": "scripts/11_build_numbers_register.py",
        "role": "Builds the numbers register by re-executing the analysis functions "
                "above, never by reading prose. Each entry records value, quoting "
                "precision, source file, locator, generating script and verification "
                "date; derived figures also record the arithmetic and both inputs.",
        "inputs": ["scripts/04_analyse.py", "scripts/10_supplementary_analyses.py",
                   f"results/run_{RUN_ID}/06_human_review_agreement_stats.json"],
        "outputs": [f"results/run_{RUN_ID}/11_numbers_register.csv"],
        "embed": True,
    },
    {
        "script": "scripts/12_check_numbers.py",
        "role": "Verification. Extracts every numeric token from a manuscript file and "
                "fails on any that no register entry matches at its stated precision, "
                "ignoring structural numbers (section and table labels, years, page "
                "ranges, citation markers, clock times, enumeration).",
        "inputs": [f"results/run_{RUN_ID}/11_numbers_register.csv", "a manuscript file"],
        "outputs": ["exit status and an unmatched-token report"],
        "embed": True,
    },
    {
        "script": "scripts/08_appendix3_supplementary_tables.py",
        "role": "Builds the Appendix 3 workbook of supplementary tables.",
        "inputs": [f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": [f"results/run_{RUN_ID}/08_appendix_3_supplementary_tables.xlsx"],
        "embed": False,
    },
    {
        "script": "scripts/09_appendix4_personas_pdf.py",
        "role": "Renders the Appendix 4 persona documentation, drawing example queries "
                "from the run so every persona card is taken from real data.",
        "inputs": ["data/study/personas.json", f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": [f"results/run_{RUN_ID}/09_appendix_4_personas.pdf"],
        "embed": False,
    },
    {
        "script": "scripts/14_build_tables_figures.py",
        "role": "Builds the manuscript's Table 1 and Figure 1 from the run outputs.",
        "inputs": [f"results/run_{RUN_ID}/03_full_results.csv"],
        "outputs": [f"results/run_{RUN_ID}/14_table1_readability_fit.md",
                    f"results/run_{RUN_ID}/14_figure1_interaction.png"],
        "embed": False,
    },
]

SUPPORT = [
    ("config.py", "Condition definitions and the include/exclude/exact keyword rules, "
                  "each with the audit history that produced it."),
    ("personalised_rag/config.py", "Run identity and paths, sampling constants "
                                   "(MAX_QA_PER_SOURCE_DOC, MIN_ANSWER_CHARS), persona "
                                   "and configuration definitions, model settings."),
    ("personalised_rag/item_selection.py", "Per-document capping and item selection."),
    ("personalised_rag/personas.py", "Deterministic persona generation."),
    ("personalised_rag/pipeline.py", "The four system configurations end to end."),
    ("personalised_rag/reranker.py", "Readability-aware reranking."),
    ("personalised_rag/readability.py", "readability_fit, signed_deviation, hit and the "
                                        "secondary readability measures."),
    ("personalised_rag/evaluate.py", "Per-output evaluation including RAGAS faithfulness."),
]


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> None:
    L: list[str] = []
    L.append("# Appendix C: Analysis Code\n")
    L.append(
        f"**Generated file — do not edit by hand.** Produced by "
        f"`scripts/13_build_appendix_c.py` on {date.today().isoformat()} "
        f"(RUN_ID={RUN_ID}, seed={SEED}, git {git_rev()}). Source code below is read "
        f"from the script files at generation time, so it is by construction the code "
        f"that ran.\n"
    )
    L.append(
        "\nThe analysis reported in the Results chapter is produced by the pipeline "
        "below, run in order. An earlier version of this appendix attributed the whole "
        "analysis to a single script; that was inaccurate, and this document is now "
        "generated from the pipeline definition so it cannot drift from the code "
        "again.\n"
    )

    L.append("\n## C.1 Pipeline overview\n")
    L.append("| # | Script | Role |\n|---|---|---|\n")
    for i, s in enumerate(PIPELINE, 1):
        role = s["role"].split(".")[0] + "."
        L.append(f"| {i} | `{s['script']}` | {role} |\n")

    L.append("\n## C.2 Supporting modules\n")
    L.append("| Module | Responsibility |\n|---|---|\n")
    for mod, desc in SUPPORT:
        L.append(f"| `{mod}` | {desc} |\n")

    L.append("\n## C.3 Reproduction\n")
    L.append(
        "From the project root, with `OPENAI_API_KEY` set:\n\n"
        "```bash\n"
        "./venv/bin/python3 scripts/01_build_index.py\n"
        "./venv/bin/python3 scripts/03_run_full.py\n"
        "./venv/bin/python3 scripts/04_analyse.py\n"
        "./venv/bin/python3 scripts/05_generate_reviewer_sample.py\n"
        "./venv/bin/python3 scripts/06_analyze_reviewer_agreement.py "
        "data/study/reviewer_R1_scored_pass3.xlsx\n"
        "./venv/bin/python3 scripts/10_supplementary_analyses.py\n"
        "./venv/bin/python3 scripts/11_build_numbers_register.py\n"
        "./venv/bin/python3 scripts/12_check_numbers.py <manuscript>\n"
        "```\n\n"
        "Sampling and persona generation are seeded, so stages 1 and the item/persona "
        "selection in stage 3 reproduce exactly. Generation itself uses deterministic "
        "decoding (temperature 0) but the API does not guarantee bit-identical output, "
        "so regenerating may produce small differences in the text and therefore in the "
        "derived measures.\n"
    )
    L.append(
        "\n**Dependencies:** numpy, pandas, scipy, statsmodels, scikit-learn, "
        "matplotlib, tabulate, openai, faiss-cpu, ragas, textstat, openpyxl, reportlab. "
        "Exact versions are pinned in `requirements-lock.txt`.\n"
    )

    L.append("\n## C.4 Source code\n")
    n = 0
    for s in PIPELINE:
        if not s["embed"]:
            continue
        n += 1
        path = PROJECT_ROOT / s["script"]
        if not path.exists():
            L.append(f"\n### C.4.{n} `{s['script']}`\n\n*File not found at generation time.*\n")
            continue
        L.append(f"\n### C.4.{n} `{s['script']}`\n")
        L.append(f"\n{s['role']}\n")
        L.append(f"\n**Inputs:** {', '.join('`%s`' % i for i in s['inputs'])}\n")
        L.append(f"\n**Outputs:** {', '.join('`%s`' % o for o in s['outputs'])}\n")
        L.append(f"\n```python\n{path.read_text().rstrip()}\n```\n")

    not_embedded = [s["script"] for s in PIPELINE if not s["embed"]]
    L.append(
        f"\n### Not reproduced in full\n\n"
        f"{', '.join('`%s`' % s for s in not_embedded)} produce presentation artefacts "
        f"rather than analysis and are omitted here for length; they are in the code "
        f"repository submitted with this dissertation.\n"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(L))
    embedded = sum(1 for s in PIPELINE if s["embed"])
    print(f"Appendix C written -> {OUT}")
    print(f"  {len(PIPELINE)} pipeline stages, {embedded} with source embedded, "
          f"{len(SUPPORT)} supporting modules")
    print(f"  {len(OUT.read_text().split()):,} words")


if __name__ == "__main__":
    main()
