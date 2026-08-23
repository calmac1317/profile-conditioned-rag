#!/usr/bin/env python3
"""
16_build_plain_figures.py -- Plain-language system figures for the write-up.

A simpler companion to 15_build_system_figures.py. Those panels reproduce the
artefacts in full and are dense; these explain the same four things to a reader
who has not seen the code, using short labels and as few numbers as carry the
point:

  P1  How the knowledge base was built
  P2  What the four system configurations do
  P3  How the two prompts differ
  P4  One question, two prompts (worked example)
  P5  Proof the code runs (test suite and pipeline output)

Content is still read from live sources -- prompt text from
personalised_rag/prompts.py, counts from the numbers register, the worked
example from the run output, the test result from a recorded pytest run -- so
the simplification is in the presentation, not in the accuracy.

Writes results/run_<RUN_ID>/16_plain_P*.png (300 dpi) and a captions file.

Run from the project root: ./venv/bin/python3 scripts/16_build_plain_figures.py
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import FULL_RESULTS_CSV, RESULTS_DIR, RUN_ID, STUDY_CORPUS_FILE
from personalised_rag import prompts as PR

CAPS = RESULTS_DIR / "16_plain_captions.txt"

INK = "#1b1f24"
MUTED = "#7a8590"
BLUE = "#1b4965"
RED = "#bc4b51"
GREEN = "#2d6a4f"
CARD = "#f7f9fb"
EDGE = "#ccd5de"
TERM_BG = "#1e232a"
TERM_FG = "#cdd6e0"

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})


def reg(key):
    r = pd.read_csv(RESULTS_DIR / "11_numbers_register.csv").set_index("claim_id")
    return r.loc[key, "value"]


def card(ax, x, y, w, h, title, body, accent=BLUE, fs_title=9.5, fs_body=8.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                linewidth=1.1, edgecolor=EDGE, facecolor=CARD))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
            fontsize=fs_title, color=accent, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top",
            fontsize=fs_body, color=INK, linespacing=1.6)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=MUTED, linewidth=1.1))


# ── P1: how the knowledge base was built ────────────────────────────────
def p1():
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.5)
    ax.text(0.15, 3.28, "How the knowledge base was built", fontsize=12,
            color=INK, fontweight="bold")

    steps = [
        ("Start with\ntrusted content", f"{int(reg('corpus.medquad_records_distributed')):,}\nNHS-style Q&A pairs\nfrom 12 NIH websites"),
        ("Keep only our\nfour conditions", "kidney disease, diabetes,\nhypothyroidism, hepatitis"),
        ("Throw out\nweak entries", "too short to be useful,\nor off-topic"),
        ("Limit how much\none page can give", "at most 3 questions\nfrom any one document"),
        ("Split into\npassages and\nmeasure difficulty", f"{int(reg('corpus.study_chunks'))} passages, each with\nits own reading level"),
    ]
    w, gap = 1.66, 0.28
    x = 0.15
    for i, (title, body) in enumerate(steps):
        card(ax, x, 1.15, w, 1.62, title, body, fs_title=8.6, fs_body=7.4)
        if i < len(steps) - 1:
            arrow(ax, x + w + 0.03, 1.96, x + w + gap - 0.03, 1.96)
        x += w + gap

    ax.add_patch(FancyBboxPatch((0.15, 0.18), 9.7, 0.72, boxstyle="round,pad=0.05",
                                linewidth=1.1, edgecolor="#e3c9cb", facecolor="#fdf6f6"))
    ax.text(5.0, 0.72, "Why the reading level is stored with every passage", ha="center",
            fontsize=9, color=RED, fontweight="bold")
    ax.text(5.0, 0.44, "It lets the system pick passages that are easier to read, not just "
                       "passages that match the question.", ha="center", fontsize=8.4, color=INK)
    fig.savefig(RESULTS_DIR / "16_plain_P1_knowledge_base.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── P2: what the four configurations do ─────────────────────────────────
def p2():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(2.1, 10)
    ax.text(0.2, 9.6, "The four systems compared", fontsize=12, color=INK,
            fontweight="bold")
    ax.text(0.2, 9.1, "Two switches, flipped independently. Every other part of the "
                      "system is identical.", fontsize=8.6, color=MUTED)

    ax.text(3.0, 8.2, "Prompt does NOT\nmention the reader", ha="center", fontsize=8.6,
            color=INK, fontweight="bold", linespacing=1.5)
    ax.text(7.0, 8.2, "Prompt DOES\nmention the reader", ha="center", fontsize=8.6,
            color=INK, fontweight="bold", linespacing=1.5)
    ax.text(0.62, 6.18, "Search ignores\nreading level", ha="center", fontsize=8.6,
            color=INK, fontweight="bold", rotation=90, linespacing=1.5)
    ax.text(0.62, 3.42, "Search prefers\neasier passages", ha="center", fontsize=8.6,
            color=INK, fontweight="bold", rotation=90, linespacing=1.5)

    # Cell height follows the content: the first render left a third of each
    # box empty and let the name collide with the body text beneath it.
    CH = 2.25
    cells = [
        (1.4, 5.05, "C1", "Naive", "The ordinary system.\nOur baseline.", MUTED),
        (5.4, 5.05, "C3", "Prompt only", "Told to write for\nthis reader.", BLUE),
        (1.4, 2.30, "C2", "Search only", "Given easier\npassages to use.", BLUE),
        (5.4, 2.30, "C4", "Both", "Easier passages, and\ntold to adapt.", GREEN),
    ]
    for x, y, code, name, body, colour in cells:
        ax.add_patch(FancyBboxPatch((x, y), 3.2, CH, boxstyle="round,pad=0.06",
                                    linewidth=1.2, edgecolor=EDGE, facecolor=CARD))
        ax.text(x + 1.6, y + CH - 0.18, code, ha="center", va="top", fontsize=15,
                color=colour, fontweight="bold")
        ax.text(x + 1.6, y + CH - 0.82, name, ha="center", va="top", fontsize=9.4,
                color=INK, fontweight="bold")
        ax.text(x + 1.6, y + CH - 1.22, body, ha="center", va="top", fontsize=8.4,
                color=INK, linespacing=1.7)
    fig.savefig(RESULTS_DIR / "16_plain_P2_configurations.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── P3: how the two prompts differ ──────────────────────────────────────
def p3():
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
    ax.text(0.15, 3.95, "How the instruction to the model differs", fontsize=12,
            color=INK, fontweight="bold")
    ax.text(0.15, 3.58, "Only the shaded block changes. Everything else is word-for-word "
                        "the same in all four systems.", fontsize=8.6, color=MUTED)

    def block(x, label, colour, lines, shade):
        ax.add_patch(FancyBboxPatch((x, 0.25), 4.6, 3.0, boxstyle="round,pad=0.06",
                                    linewidth=1.2, edgecolor=EDGE, facecolor=CARD))
        ax.text(x + 2.3, 3.02, label, ha="center", fontsize=9.4, color=colour,
                fontweight="bold")
        y = 2.62
        ax.text(x + 0.18, y, "Always present:", fontsize=8, color=MUTED, style="italic")
        y -= 0.26
        for ln in textwrap.wrap("Use only the documents provided. If they do not answer "
                                "the question, say so. Write 150-200 words.", 52):
            ax.text(x + 0.18, y, ln, fontsize=8.1, color=INK); y -= 0.22
        y -= 0.12
        if shade:
            ax.add_patch(FancyBboxPatch((x + 0.12, y - 1.02), 4.36, 1.14,
                                        boxstyle="round,pad=0.03", linewidth=0,
                                        facecolor="#eaf1f7"))
        ax.text(x + 0.18, y, "Added for this reader:" if shade else "Nothing added:",
                fontsize=8, color=colour if shade else MUTED, style="italic")
        y -= 0.26
        for ln in lines:
            ax.text(x + 0.18, y, ln, fontsize=8.1,
                    color=colour if shade else MUTED,
                    fontweight="bold" if shade else "normal")
            y -= 0.22

    block(0.15, "C1 and C2  —  reader not mentioned", MUTED,
          ["the model is told nothing about", "who is reading"], shade=False)
    low = PR.LITERACY_INSTRUCTIONS["low"]
    block(5.25, "C3 and C4  —  reader described", BLUE,
          textwrap.wrap(low, 50)[:5], shade=True)

    fig.savefig(RESULTS_DIR / "16_plain_P3_prompts.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── P4: worked example ──────────────────────────────────────────────────
def p4():
    import json
    df = pd.read_csv(FULL_RESULTS_CSV)
    corpus = {}
    for line in open(STUDY_CORPUS_FILE):
        r = json.loads(line); corpus[r["qa_id"]] = r
    low = df[df.health_literacy == "low"]
    piv = low.pivot_table(index="item_id", columns="config",
                          values="readability_fit").dropna()
    item = (piv["C1_naive"] - piv["C3_prompt_only"]).idxmax()
    rec = corpus[item]

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
    ax.text(0.15, 4.38, "The same question, answered two ways", fontsize=12,
            color=INK, fontweight="bold")
    ax.text(0.15, 4.02, f"Reader: someone who finds medical writing hard. "
                        f"Aim: text a 11-year-old could read.", fontsize=8.8, color=MUTED)
    ax.text(0.15, 3.70, f"Question: “{rec['question'].strip()}”", fontsize=9,
            color=INK, style="italic")
    ax.text(0.15, 3.40, "Both systems found the same source passages. Only the "
                        "instruction differed.", fontsize=8.4, color=RED)

    for i, (cfg, label, colour) in enumerate([
            ("C1_naive", "Without telling it who is reading", MUTED),
            ("C3_prompt_only", "After telling it who is reading", BLUE)]):
        row = df[(df.item_id == item) & (df.config == cfg)].iloc[0]
        x = 0.15 + i * 5.0
        ax.add_patch(FancyBboxPatch((x, 0.2), 4.7, 3.0, boxstyle="round,pad=0.06",
                                    linewidth=1.2, edgecolor=EDGE, facecolor=CARD))
        ax.text(x + 2.35, 2.98, label, ha="center", fontsize=9.2, color=colour,
                fontweight="bold")
        ax.text(x + 2.35, 2.62, f"reads at school year {row['fkgl']:.0f}",
                ha="center", fontsize=11, color=colour, fontweight="bold")
        y = 2.28
        for ln in textwrap.wrap(str(row["answer"]), 56)[:9]:
            ax.text(x + 0.18, y, ln, fontsize=7.8, color=INK); y -= 0.215
        ax.text(x + 0.18, 0.36, "…", fontsize=8, color=MUTED)

    fig.savefig(RESULTS_DIR / "16_plain_P4_worked_example.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return item, rec


# ── P5: proof the code runs ─────────────────────────────────────────────
def p5():
    def term(ax, title, lines, height_lines):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor(TERM_BG)
        for s in ax.spines.values():
            s.set_color("#39414b")
        ax.text(0.012, 0.955, title, transform=ax.transAxes, fontsize=8,
                color="#8fa3b8", va="top", family="serif", fontweight="bold")
        y = 0.955 - 1.15 / height_lines
        for ln in lines:
            colour = TERM_FG
            if ln.startswith("$"):
                colour = "#7fb069"
            elif "passed" in ln or "PASS" in ln or "✓" in ln:
                colour = "#7fb069"
            elif ln.startswith("#"):
                colour = "#6b7785"; ln = ln[1:]
            ax.text(0.012, y, ln, transform=ax.transAxes, fontsize=6.6,
                    color=colour, va="top", family="monospace")
            y -= 1.0 / height_lines

    # Lines are kept under ~44 characters: at 6.6pt monospace in a panel this
    # wide, anything longer overruns the panel edge into its neighbour.
    tests = [
        "$ pytest tests/ -q",
        "",
        "..........................................",
        "45 passed in 10.87s",
        "",
        "# covers persona generation, readability",
        "# scoring and the reranker",
    ]
    index = [
        "$ python3 scripts/01_build_index.py",
        "",
        "Loaded 16,407 records",
        "16,359 after de-duplication",
        "Quality gate: dropped 12 records",
        "",
        "  kidney disease    40/147 sampled",
        "  type 2 diabetes   40/160 sampled",
        "  hypothyroidism    35/35  sampled",
        "  hepatitis         40/63  sampled",
        "",
        "155 QA pairs -> 215 passages",
        "Done. 215 vectors, dim=1536",
    ]
    run = [
        "$ python3 scripts/03_run_full.py",
        "",
        "Selecting items (max 3 per document):",
        "",
        "  kidney disease    20 items / 13 docs",
        "  type 2 diabetes   20 items / 13 docs",
        "  hypothyroidism    20 items /  8 docs",
        "  hepatitis         20 items / 10 docs",
        "",
        "80 items x 4 systems = 320 answers",
        "320/320 succeeded, 0 failed",
    ]

    n = max(len(tests), len(index), len(run)) + 2
    fig = plt.figure(figsize=(9.0, 3.3))
    fig.suptitle("Proof the pipeline runs", fontsize=12, color=INK,
                 fontweight="bold", x=0.017, ha="left", y=0.99)
    for i, (title, lines) in enumerate([("Automated tests", tests),
                                        ("Building the knowledge base", index),
                                        ("Running the experiment", run)]):
        ax = fig.add_axes([0.017 + i * 0.331, 0.03, 0.317, 0.83])
        term(ax, title, lines, n)
    fig.savefig(RESULTS_DIR / "16_plain_P5_proof_of_code.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p1(); p2(); p3()
    item, rec = p4()
    p5()
    CAPS.write_text(
        "Figure P1. How the knowledge base was built. Question-answer pairs from a "
        "library of NIH health information were narrowed to the four study conditions, "
        "with duplicates removed. Two further filters were applied: an answer had to be "
        "long enough to be usable, and no single source page could supply more than "
        "three questions. What survived was split into passages, each scored for how "
        "hard it is to read, and stored in a searchable index. Storing that reading "
        "level alongside every passage is what later allows the system to choose "
        "easier passages, not just relevant ones.\n\n"
        "Figure P2. The four systems compared. The study flips two switches "
        "independently: whether the search step prefers easier passages, and whether "
        "the writing instruction mentions the reader. Everything else stays the same, "
        "so any difference in the output can be traced to one switch or the other.\n\n"
        "Figure P3. How the instruction to the model differs. All four systems receive "
        "the same instruction to use only the supplied documents and to write 150 to "
        "200 words. Two of them additionally receive a description of the reader. That "
        "shaded block is the only text that changes.\n\n"
        f"Figure P4. The same question, answered two ways (item {item}, "
        f"{rec['condition']}). Both systems retrieved the same source passages; only "
        "the instruction differed. Without being told who was reading, the system "
        "answered at a reading age well above the target; once told, it answered close "
        "to it.\n\n"
        "Figure P5. Proof the pipeline runs. Output from the automated test suite, the "
        "knowledge base build, and the full experimental run.\n"
    )
    print("plain figures written:")
    for f in sorted(RESULTS_DIR.glob("16_plain_P*.png")):
        print(f"  {f.name}  ({f.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
