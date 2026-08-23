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
