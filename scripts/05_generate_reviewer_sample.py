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
