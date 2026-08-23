#!/usr/bin/env python3
"""
07_dissertation_snippets.py -- Generate copy-paste dissertation text for the
human expert validation sub-study:

  3.7 Human Expert Validation   (Methods)   -- ~200 words
  4.5 Agreement Statistics       (Results)   -- ~200 words
  Limitations subsection         (Discussion) -- ~150 words

The Methods snippet only needs the sample itself (data/study/reviewer_sample_60.csv,
written by script 05) and can be generated as soon as the sample exists. The
Results and Limitations snippets need the real reviewer's numbers
(results/run_<RUN_ID>/06_human_review_agreement_stats.json, written by script 06) --
if that file doesn't exist yet, this script still writes the Methods
section and prints a clear note instead of fabricating Results/Discussion
numbers.

Run from the project root: ./venv/bin/python3 scripts/07_dissertation_snippets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import RESULTS_DIR, STUDY_DATA  # noqa: E402

SAMPLE_CSV = STUDY_DATA / "reviewer_sample_48.csv"
STATS_JSON = RESULTS_DIR / "06_human_review_agreement_stats.json"
SNIPPETS_MD = RESULTS_DIR / "07_dissertation_snippets_human_review.md"


# Duplicated from script 06 rather than imported, since a filename starting
# with a digit isn't importable as a normal module -- keeps each script
# runnable standalone per the brief.
def interpret_rho(rho: float) -> str:
    a = abs(rho)
    if a < 0.30:
        band = "weak"
    elif a < 0.50:
        band = "moderate"
    elif a < 0.70:
        band = "strong"
    else:
        band = "very strong"
    return f"{band} {'positive' if rho >= 0 else 'negative'} correlation"


def interpret_kappa(k: float) -> str:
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


def load_sample() -> pd.DataFrame:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(f"Cannot find {SAMPLE_CSV}. Run scripts/05_generate_reviewer_sample.py first.")
    return pd.read_csv(SAMPLE_CSV)


def load_stats() -> dict | None:
    if not STATS_JSON.exists():
        return None
    return json.loads(STATS_JSON.read_text())


CORPUS_SIZE = 320  # total generated outputs (20 queries x 4 conditions x 4 configs)


def methods_snippet(sample: pd.DataFrame) -> str:
    n = len(sample)
    n_configs = sample["config"].nunique()
    n_conditions = sample["condition"].nunique()
    config_counts = sample["config"].value_counts()
    condition_counts = sample["condition"].value_counts()

    return (
        "### 3.7 Human Expert Validation\n\n"
        f"To validate whether the automated readability and faithfulness metrics reflect "
        f"clinically meaningful quality, a {n}-item sample ({n / CORPUS_SIZE:.0%} of the {CORPUS_SIZE} generated "
        f"outputs) was drawn using multi-way stratified random sampling across "
        f"{n_configs} system configurations, two health-literacy levels, and {n_conditions} chronic "
        f"conditions (seed=42 for reproducibility). Because the underlying design is a balanced "
        f"{n_conditions}x{n_configs}x2 factorial, proportional allocation across the resulting "
        f"{n_conditions * n_configs * 2} strata was carried out with the largest-remainder method, yielding "
        f"{config_counts.min()}-{config_counts.max()} items per configuration, "
        f"{sample['health_literacy'].value_counts().min()}-{sample['health_literacy'].value_counts().max()} "
        f"per literacy level, and {condition_counts.min()}-{condition_counts.max()} per condition. "
        "A qualified clinical reviewer [insert reviewer credentials/specialty] scored each item on "
        "two 0-10 dimensions -- Medical_Accuracy_Score and Clarity_Score -- via a purpose-built "
        "Excel template that displayed the generated answer alongside its condition and system "
        "configuration label (reviewer was not blinded to configuration; see Limitations). Agreement "
        "between the reviewer's scores and the corresponding automated metrics (`readability_fit` for "
        "Clarity, `faithfulness` for Medical Accuracy) was assessed using Spearman's rank correlation "
        "and Cohen's kappa on a binarised acceptability threshold (>=6/10)."
    )


def results_snippet(stats: dict) -> str:
    sc = stats["spearman_clarity_vs_readability_fit"]
    sa = stats["spearman_accuracy_vs_faithfulness"]
    kp = stats["cohens_kappa_acceptability"]
    dm = stats["descriptives_medical_accuracy_score"]
    dc = stats["descriptives_clarity_score"]

    return (
        "### 4.5 Agreement Statistics\n\n"
        f"The expert reviewer scored {kp['n']} of the sampled items with complete data on both "
        f"dimensions. Reviewer Medical Accuracy scores were high overall (M={dm['mean']:.2f}, "
        f"SD={dm['sd']:.2f}, range {dm['min']:.0f}-{dm['max']:.0f}), as were Clarity scores "
        f"(M={dc['mean']:.2f}, SD={dc['sd']:.2f}, range {dc['min']:.0f}-{dc['max']:.0f}). Clarity "
        f"scores correlated with the automated `readability_fit` metric at rho={sc['rho']:.2f} "
        f"(p={sc['p_value']:.4f}, n={sc['n']}), a {interpret_rho(sc['rho'])}. Medical Accuracy scores "
        f"correlated with the automated `faithfulness` metric at rho={sa['rho']:.2f} "
        f"(p={sa['p_value']:.4f}, n={sa['n']}), a {interpret_rho(sa['rho'])}. Binarising both the human "
        f"and automated scores at an acceptability threshold of >=6/10 (human) and faithfulness>="
        f"{kp['faithfulness_acceptable_threshold']} plus target-grade hit (automated), Cohen's kappa "
        f"between the two acceptability calls was kappa={kp['kappa']:.2f} (n={kp['n']}), indicating "
        f"{interpret_kappa(kp['kappa'])} per Landis and Koch's (1977) benchmarks. Human-rated items "
        f"were judged acceptable {kp['human_acceptable_rate']*100:.1f}% of the time, versus "
        f"{kp['automated_acceptable_rate']*100:.1f}% under the automated criterion."
    )


def discussion_snippet(stats: dict, n_sample: int) -> str:
    sc = stats["spearman_clarity_vs_readability_fit"]
    sa = stats["spearman_accuracy_vs_faithfulness"]
    kp = stats["cohens_kappa_acceptability"]

    return (
        "### Limitations (Human Expert Validation)\n\n"
        f"This validation rests on a single reviewer scoring {kp['n']} of {CORPUS_SIZE} items "
        f"({n_sample / CORPUS_SIZE:.0%} sampled), so no "
        "inter-rater reliability estimate is available and idiosyncratic scoring tendencies cannot be "
        "ruled out; a second independent reviewer would strengthen the claim. The reviewer was not "
        "blinded to system configuration, which risks expectation bias favouring the "
        "hypothesised-superior conditions. The acceptability threshold (>=6/10 for human scores, "
        f"faithfulness>={kp['faithfulness_acceptable_threshold']} for the automated proxy) was set a "
        "priori but is ultimately a judgement call, and the "
        f"{interpret_kappa(kp['kappa'])} (kappa={kp['kappa']:.2f}) between human and automated "
        "acceptability calls shows the two criteria are not interchangeable even where the underlying "
        f"correlations are {interpret_rho(sc['rho']).split()[0]}-to-{interpret_rho(sa['rho']).split()[0]}. "
        f"Generalising these findings to the full {CORPUS_SIZE}-item corpus therefore assumes the sampled items "
        "are representative and that reviewer judgement itself is a valid gold standard, neither of "
        "which is independently verified here."
    )


def main() -> None:
    sample = load_sample()
    stats = load_stats()

    sections = [methods_snippet(sample)]

    if stats is None:
        note = (
            "> **Results and Limitations sections not generated.** "
            f"{STATS_JSON} was not found -- run scripts/06_analyze_reviewer_agreement.py "
            "on the reviewer's completed scoring file first, then re-run this script."
        )
        sections.append(note)
        print(note)
    else:
        sections.append(results_snippet(stats))
        sections.append(discussion_snippet(stats, n_sample=len(sample)))

    output = "\n\n---\n\n".join(sections)
    SNIPPETS_MD.write_text(output)

    print(output)
    print(f"\nSaved: {SNIPPETS_MD}")


if __name__ == "__main__":
    main()
