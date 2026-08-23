#!/usr/bin/env python3
"""
14_build_tables_figures.py -- Build the manuscript's Table 1 and Figure 1.

Both are generated from the run outputs rather than transcribed, so every value
traces to the same source as the numbers register and cannot drift from it.

JMIR conventions followed:
  - Table captions are sentence case and carry superscript lowercase footnotes.
  - Tables stay in the body of the manuscript, placed after first mention.
  - Figures are NOT embedded in the manuscript. They are uploaded separately as
    .png or .jpeg and their captions are entered in the submission system, so
    the caption is emitted here as a separate text file to paste in.
  - Figure text uses a serif face to match the typeset manuscript.

Writes to results/run_<RUN_ID>/:
  14_table1_readability_fit.md    Table 1, markdown, ready to paste
  14_figure1_interaction.png      Figure 1, 300 dpi
  14_figure1_caption.txt          Figure 1 caption for the submission system

Run from the project root: ./venv/bin/python3 scripts/14_build_tables_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, RUN_ID

TABLE1 = RESULTS_DIR / "14_table1_readability_fit.md"
FIGURE1 = RESULTS_DIR / "14_figure1_interaction.png"
FIGCAP = RESULTS_DIR / "14_figure1_caption.txt"

CONFIG_ORDER = ["C1_naive", "C2_retrieval_only", "C3_prompt_only", "C4_combined"]
CONFIG_LABEL = {
    "C1_naive": "C1, naive",
    "C2_retrieval_only": "C2, retrieval conditioning only",
    "C3_prompt_only": "C3, prompt conditioning only",
    "C4_combined": "C4, combined",
}
SHORT = {"C1_naive": "C1", "C2_retrieval_only": "C2",
         "C3_prompt_only": "C3", "C4_combined": "C4"}
LIT_ORDER = ["high", "low"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.linewidth": 0.8,
})


def build_table1(valid: pd.DataFrame) -> str:
    """Table 1: readability fit by configuration and health literacy."""
    g = valid.groupby(["config", "health_literacy"])["readability_fit"]
    stats = g.agg(n="count", mean="mean", sd="std", median="median").round(3)

    rows = ["| Configuration | Health literacy | n | Mean (SD) | Median |",
            "|---|---|---|---|---|"]
    for cfg in CONFIG_ORDER:
        for i, lit in enumerate(LIT_ORDER):
            r = stats.loc[(cfg, lit)]
            label = CONFIG_LABEL[cfg] if i == 0 else ""
            rows.append(
                f"| {label} | {lit.capitalize()} | {int(r['n'])} | "
                f"{r['mean']:.3f} ({r['sd']:.3f}) | {r['median']:.3f} |"
            )

    out = [
        "Table 1. Readability fit by system configuration and health literacy "
        "level.^a,b,c\n",
        "\n".join(rows),
        "",
        "^aReadability fit is the absolute difference between the Flesch-Kincaid grade "
        "level of the generated output and the patient profile's target reading grade; "
        "lower values indicate a closer fit and zero indicates an exact match.",
        "^bTarget reading grades were 6 for low health literacy and 12 for high health "
        "literacy.",
        "^cCell sizes vary because outputs shorter than 100 words were excluded from "
        "readability scoring under the pre-specified validity threshold.",
    ]
    return "\n".join(out) + "\n"


def build_figure1(valid: pd.DataFrame) -> None:
    """Figure 1: the configuration by health literacy crossover.

    An interaction plot is the right form here because the finding is a change
    of direction, not of magnitude: two lines that cross carry that at a glance
    in a way a grouped bar chart does not. Means are shown with 95% confidence
    intervals so the reader can see the separation is not marginal.
    """
    g = valid.groupby(["config", "health_literacy"])["readability_fit"]
    stats = g.agg(n="count", mean="mean", sd="std")
    stats["se"] = stats["sd"] / np.sqrt(stats["n"])
    stats["ci"] = 1.96 * stats["se"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(CONFIG_ORDER))
    styles = {
        "high": dict(color="#1b4965", marker="o", linestyle="-",
                     label="High health literacy (target grade 12)"),
        "low": dict(color="#bc4b51", marker="s", linestyle="--",
                    label="Low health literacy (target grade 6)"),
    }
    for lit in LIT_ORDER:
        means = [stats.loc[(c, lit), "mean"] for c in CONFIG_ORDER]
        cis = [stats.loc[(c, lit), "ci"] for c in CONFIG_ORDER]
        ax.errorbar(x, means, yerr=cis, capsize=3, linewidth=1.6,
                    markersize=6, **styles[lit])

    # Perfect fit is zero; mark it so "lower is better" is visible on the axis.
    ax.axhline(0, color="#888888", linewidth=0.8, linestyle=":")
    ax.text(len(CONFIG_ORDER) - 0.55, 0.18, "perfect fit", fontsize=8,
            color="#666666", ha="right")

    # Headroom for the band labels, so they cannot collide with the data or
    # the legend. Set before the labels are placed, since they position
    # against the final limit.
    top = max(stats["mean"] + stats["ci"]) * 1.22
    ax.set_ylim(-0.6, top)

    # The crossover sits between the unconditioned and prompt-conditioned
    # pairs; mark that boundary rather than annotating a single point.
    ax.axvline(1.5, color="#cccccc", linewidth=0.8)
    ax.text(0.75, top * 0.97, "no prompt conditioning", fontsize=8,
            color="#555555", ha="center", va="top", style="italic")
    ax.text(2.75, top * 0.97, "prompt conditioning", fontsize=8,
            color="#555555", ha="center", va="top", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONFIG_ORDER])
    ax.set_xlabel("System configuration")
    ax.set_ylabel("Readability fit (grade levels from target)\nlower is better")
    ax.set_xlim(-0.4, len(CONFIG_ORDER) - 0.6)
    # Legend below the axes: the data fills the panel, so any in-panel
    # placement overlaps either the lines or the band labels.
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=2, handlelength=2.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    FIGCAP.write_text(
        "Figure 1. Interaction between system configuration and health literacy on "
        "readability fit. Points are cell means with 95% confidence intervals. "
        "Readability fit is the absolute difference between the Flesch-Kincaid grade "
        "level of the output and the profile's target reading grade, so lower values "
        "indicate a closer fit and the dotted line at zero marks an exact match. "
        "Target grades were 6 for low and 12 for high health literacy. The lines cross "
        "between the configurations without prompt conditioning (C1, C2) and those "
        "with it (C3, C4): prompt conditioning moves low-literacy outputs close to "
        "target while moving high-literacy outputs further from it.\n"
    )


def main() -> None:
    df = pd.read_csv(FULL_RESULTS_CSV)
    valid = df.dropna(subset=["readability_fit"]).copy()

    TABLE1.parent.mkdir(parents=True, exist_ok=True)
    TABLE1.write_text(build_table1(valid))
    print(f"Table 1  -> {TABLE1}")

    build_figure1(valid)
    print(f"Figure 1 -> {FIGURE1}  (300 dpi)")
    print(f"  caption -> {FIGCAP}")
    print(f"\nRUN_ID={RUN_ID}; {len(valid)} of {len(df)} rows carry a readability value.")


if __name__ == "__main__":
    main()
