#!/usr/bin/env python3
"""
08_appendix3_supplementary_tables.py -- Build the Appendix 3 supplementary
tables workbook: per-condition readability and faithfulness breakdowns,
hit-rate cross-tabs, and per-config summary statistics.

Column names/values used here match results/run_<RUN_ID>/03_full_results.csv as
actually written by the pipeline (scripts/03_run_full.py), which differ
slightly from shorthand used elsewhere:
  - condition:       full lowercase text, e.g. "chronic kidney disease"
                      (not "CKD")
  - config:          e.g. "C1_naive" (not bare "C1") -- CONFIG_LABELS below
                      maps to the short C1-C4 labels for table rows
  - health_literacy: "high" / "low" (not "literacy")
  - hit:             existing boolean column, already computed as
                      readability_fit <= HIT_TOLERANCE_GRADES (1.0 grade,
                      see personalised_rag/config.py) -- reused directly for
                      Sheet 3 rather than recomputed, so the appendix stays
                      consistent with every other results table in this repo.

Run from the project root: ./venv/bin/python3 scripts/08_appendix3_supplementary_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR  # noqa: E402

OUTPUT_XLSX = RESULTS_DIR / "08_appendix_3_supplementary_tables.xlsx"

CONFIG_ORDER = ["C1_naive", "C2_retrieval_only", "C3_prompt_only", "C4_combined"]
CONFIG_LABELS = {"C1_naive": "C1", "C2_retrieval_only": "C2", "C3_prompt_only": "C3", "C4_combined": "C4"}

CONDITION_ORDER = [
    "chronic kidney disease", "type 2 diabetes", "hypothyroidism",
    "hepatitis",
]
CONDITION_LABELS = {
    "chronic kidney disease": "Chronic Kidney Disease (CKD)",
    "type 2 diabetes": "Type 2 Diabetes",
    "hypothyroidism": "Hypothyroidism",
    "hepatitis": "Hepatitis",
}
LITERACY_ORDER = ["high", "low"]

REQUIRED_COLS = ["item_id", "condition", "config", "health_literacy", "readability_fit", "faithfulness", "word_count", "hit"]

# ── Styling constants ────────────────────────────────────────────────────────
HEADER_FILL = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
HEADER_FONT = Font(bold=True)
THIN = Side(style="thin", color="999999")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
RIGHT_ALIGN = Alignment(horizontal="right")
CENTER_ALIGN = Alignment(horizontal="center")


def load_data() -> pd.DataFrame:
    if not FULL_RESULTS_CSV.exists():
        raise FileNotFoundError(f"Cannot find {FULL_RESULTS_CSV}. Check the path or run scripts/03_run_full.py first.")
    df = pd.read_csv(FULL_RESULTS_CSV)
    if df.empty:
        raise ValueError(f"{FULL_RESULTS_CSV} loaded but has 0 rows.")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"full_results.csv is missing required column(s): {missing}. Columns present: {list(df.columns)}")

    unexpected_conditions = set(df["condition"].unique()) - set(CONDITION_ORDER)
    if unexpected_conditions:
        raise ValueError(f"Unrecognised condition value(s): {unexpected_conditions}. Expected one of {CONDITION_ORDER}.")
    unexpected_configs = set(df["config"].unique()) - set(CONFIG_ORDER)
    if unexpected_configs:
        raise ValueError(f"Unrecognised config value(s): {unexpected_configs}. Expected one of {CONFIG_ORDER}.")

    return df


def mean_sd_n(series: pd.Series) -> tuple[float, float, int]:
    """Sample mean, sample SD (ddof=1), and non-null count for one group."""
    clean = series.dropna()
    n = len(clean)
    mean = float(clean.mean()) if n else float("nan")
    sd = float(clean.std(ddof=1)) if n > 1 else 0.0
    return mean, sd, n


def style_header_row(ws: Worksheet, row: int, n_cols: int) -> None:
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER_ALIGN
        cell.border = BORDER


def write_row(ws: Worksheet, row: int, values: list, border: bool = True, right_align_from: int = 2) -> None:
    for col, val in enumerate(values, start=1):
        cell = ws.cell(row=row, column=col, value=val)
        if border:
            cell.border = BORDER
        if col >= right_align_from and isinstance(val, (int, float)):
            cell.alignment = RIGHT_ALIGN
            cell.number_format = "0.00"


def autofit_columns(ws: Worksheet, widths: dict[str, int]) -> None:
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


# ── Sheet 1 & 2: per-condition breakdown of a continuous metric ─────────────

def write_per_condition_sheet(wb: Workbook, sheet_name: str, df: pd.DataFrame, value_col: str) -> int:
    ws = wb.create_sheet(sheet_name)
    row = 1
    n_data_rows = 0

    for condition in CONDITION_ORDER:
        cond_df = df[df["condition"] == condition]

        ws.cell(row=row, column=1, value=f"Condition: {CONDITION_LABELS[condition]}")
        ws.cell(row=row, column=1).font = Font(bold=True)
        for col in range(1, 5):
            ws.cell(row=row, column=col).fill = HEADER_FILL
        row += 1

        headers = ["Configuration", "High-Lit M (SD) n", "Low-Lit M (SD) n", "Overall M (SD) n"]
        for col, h in enumerate(headers, start=1):
            ws.cell(row=row, column=col, value=h)
        style_header_row(ws, row, len(headers))
        row += 1

        for config in CONFIG_ORDER:
            grp = cond_df[cond_df["config"] == config]
            hi_m, hi_sd, hi_n = mean_sd_n(grp.loc[grp["health_literacy"] == "high", value_col])
            lo_m, lo_sd, lo_n = mean_sd_n(grp.loc[grp["health_literacy"] == "low", value_col])
            all_m, all_sd, all_n = mean_sd_n(grp[value_col])

            write_row(ws, row, [
                CONFIG_LABELS[config],
                f"{hi_m:.2f} ({hi_sd:.2f}) n={hi_n}",
                f"{lo_m:.2f} ({lo_sd:.2f}) n={lo_n}",
                f"{all_m:.2f} ({all_sd:.2f}) n={all_n}",
            ])
            ws.cell(row=row, column=1).border = BORDER
            row += 1
            n_data_rows += 1

        row += 1  # blank spacer row between condition blocks

    autofit_columns(ws, {"A": 20, "B": 24, "C": 24, "D": 24})
    return n_data_rows


# ── Sheet 3: hit-rate cross-tab ──────────────────────────────────────────────

def write_hit_rate_sheet(wb: Workbook, df: pd.DataFrame) -> int:
    ws = wb.create_sheet("Hit Rate Analysis")

    combo_cols = [(cfg, lit) for cfg in CONFIG_ORDER for lit in LITERACY_ORDER]
    headers = ["Condition"] + [f"{CONFIG_LABELS[cfg]} {'HL' if lit == 'high' else 'LL'}" for cfg, lit in combo_cols]
    for col, h in enumerate(headers, start=1):
        ws.cell(row=1, column=col, value=h)
    style_header_row(ws, 1, len(headers))

    row = 2
    for condition in CONDITION_ORDER:
        cond_df = df[df["condition"] == condition]
        ws.cell(row=row, column=1, value=CONDITION_LABELS[condition]).border = BORDER
        for col, (cfg, lit) in enumerate(combo_cols, start=2):
            grp = cond_df[(cond_df["config"] == cfg) & (cond_df["health_literacy"] == lit)]
            hit_rate = float(grp["hit"].mean() * 100) if len(grp) else float("nan")
            cell = ws.cell(row=row, column=col, value=f"{hit_rate:.1f}%")
            cell.border = BORDER
            cell.alignment = RIGHT_ALIGN
        row += 1

    autofit_columns(ws, {get_column_letter(c): (22 if c == 1 else 9) for c in range(1, len(headers) + 1)})
    return len(CONDITION_ORDER)


# ── Sheet 4: overall summary by config ───────────────────────────────────────

def write_summary_sheet(wb: Workbook, df: pd.DataFrame) -> int:
    ws = wb.create_sheet("Summary Statistics by Config")

    headers = [
        "Config",
        "Readability Mean", "Readability SD", "Readability Median", "Readability Min", "Readability Max",
        "Faithfulness Mean", "Faithfulness SD", "Faithfulness Median", "Faithfulness Min", "Faithfulness Max",
        "Word Count Mean", "Word Count SD",
    ]
    for col, h in enumerate(headers, start=1):
        ws.cell(row=1, column=col, value=h)
    style_header_row(ws, 1, len(headers))

    row = 2
    for config in CONFIG_ORDER:
        grp = df[df["config"] == config]
        rd, fa, wc = grp["readability_fit"], grp["faithfulness"], grp["word_count"]
        write_row(ws, row, [
            CONFIG_LABELS[config],
            float(rd.mean()), float(rd.std(ddof=1)), float(rd.median()), float(rd.min()), float(rd.max()),
            float(fa.mean()), float(fa.std(ddof=1)), float(fa.median()), float(fa.min()), float(fa.max()),
            float(wc.mean()), float(wc.std(ddof=1)),
        ])
        ws.cell(row=row, column=1).border = BORDER
        row += 1

    autofit_columns(ws, {get_column_letter(c): 18 for c in range(1, len(headers) + 1)})
    return len(CONFIG_ORDER)


def main() -> None:
    df = load_data()

    wb = Workbook()
    wb.remove(wb.active)  # drop the default blank sheet

    n1 = write_per_condition_sheet(wb, "Per-Condition Readability", df, "readability_fit")
    print(f"Sheet 'Per-Condition Readability' created with {n1} rows")

    n2 = write_per_condition_sheet(wb, "Per-Condition Faithfulness", df, "faithfulness")
    print(f"Sheet 'Per-Condition Faithfulness' created with {n2} rows")

    n3 = write_hit_rate_sheet(wb, df)
    print(f"Sheet 'Hit Rate Analysis' created with {n3} rows")

    n4 = write_summary_sheet(wb, df)
    print(f"Sheet 'Summary Statistics by Config' created with {n4} rows")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wb.save(OUTPUT_XLSX)

    total_n = len(df)
    print(f"\nVerification: total N = {total_n}")
    if total_n != 320:
        print(f"WARNING: expected N = 320, got {total_n}.")

    size_kb = OUTPUT_XLSX.stat().st_size / 1024
    print(f"\nSaved: {OUTPUT_XLSX} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
