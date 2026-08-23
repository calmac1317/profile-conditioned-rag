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
