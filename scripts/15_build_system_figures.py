#!/usr/bin/env python3
"""
15_build_system_figures.py -- Render the system-documentation figures:
knowledge base construction, prompt design, and a worked experimental example.

These are RENDERED PANELS of real project artefacts, not screen captures. Every
string shown is read from the live source at generation time -- the prompt
templates from personalised_rag/prompts.py, the record shapes from the corpus
and FAISS metadata, the counts from the numbers register, and the worked
example from the run output. Nothing is mocked up, so the figures cannot drift
from the system they document.

Writes results/run_<RUN_ID>/15_figure_S*.png (300 dpi) plus a captions file.

Run from the project root: ./venv/bin/python3 scripts/15_build_system_figures.py
"""

from __future__ import annotations

import json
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

from personalised_rag.config import (FULL_RESULTS_CSV, RESULTS_DIR, RUN_ID,
                                     STUDY_CORPUS_FILE, CHUNKED_FILE, FAISS_META,
                                     CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS,
                                     EMBED_DIM, TOP_K_FINAL, ALPHA, MAX_DEV)
from personalised_rag import prompts as PR

CAPTIONS = RESULTS_DIR / "15_figure_captions.txt"

INK = "#1b1f24"
MUTED = "#6a737d"
ACCENT = "#1b4965"
WARM = "#bc4b51"
PANEL = "#f6f8fa"
TERM_BG = "#22272e"
TERM_FG = "#d7dde5"

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})


# Vertical rhythm, in inches. Panels are sized from these so a short block
# does not leave a tall empty box, which is what the first render produced.
LINE_H = 0.118
TITLE_H = 0.20
PAD = 0.10


def panel_height(lines, has_title=True) -> float:
    """Height in inches needed to hold `lines` (plus an optional title)."""
    return PAD * 2 + (TITLE_H if has_title else 0) + len(lines) * LINE_H


def code_panel(ax, lines, bg=PANEL, fg=INK, size=6.4, title=None, title_color=ACCENT):
    """Draw a monospaced block on an axis, styled like a code listing.

    Line spacing is computed from the axis height in inches so it stays
    constant regardless of how tall the panel is."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d0d7de"); s.set_linewidth(0.8)
    ax.set_facecolor(bg)
    h_in = ax.get_position().height * ax.figure.get_figheight()
    step = LINE_H / h_in
    y = 1 - (PAD / h_in)
    if title:
        ax.text(0.015, y, title, transform=ax.transAxes, fontsize=7.4,
                color=title_color, fontweight="bold", va="top", family="serif")
        y -= TITLE_H / h_in
    for ln in lines:
        colour = fg
        weight = "normal"
        if ln.startswith("##"):
            colour, weight, ln = MUTED, "normal", ln[2:]
        elif ln.startswith("!!"):
            colour, weight, ln = WARM, "bold", ln[2:]
        elif ln.startswith("++"):
            colour, weight, ln = ACCENT, "bold", ln[2:]
        ax.text(0.015, y, ln, transform=ax.transAxes, fontsize=size, color=colour,
                va="top", family="monospace", fontweight=weight)
        y -= step


# ── S1: knowledge base construction ─────────────────────────────────────
def figure_s1():
    reg = pd.read_csv(RESULTS_DIR / "11_numbers_register.csv").set_index("claim_id")
    g = lambda k: reg.loc[k, "value"]

    fig = plt.figure(figsize=(9.2, 4.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.35)

    stages = [
        ("MedQuAD corpus\n(12 NIH sources)", f"{int(g('corpus.medquad_records_distributed')):,} QA records"),
        ("De-duplicate\nquestion + answer", f"{int(g('corpus.medquad_records_deduped')):,} records"),
        ("Condition matching\ninclude / exclude / exact", "4 condition buckets"),
        ("Quality + diversity gates\n≥200 chars, ≤3 QA per document", f"{int(g('corpus.study_qa_pairs'))} QA pairs"),
        (f"Chunk {CHUNK_SIZE_WORDS}w / {CHUNK_OVERLAP_WORDS}w overlap\nscore FKGL per chunk", f"{int(g('corpus.study_chunks'))} chunks"),
        (f"Embed + index\ntext-embedding-3-small", f"FAISS, {EMBED_DIM}-dim"),
    ]
    x = 0.35
    for i, (label, count) in enumerate(stages):
        w = 1.42
        box = FancyBboxPatch((x, 2.92), w, 1.18, boxstyle="round,pad=0.06",
                             linewidth=1.0, edgecolor="#c8d1da", facecolor=PANEL)
        ax.add_patch(box)
        ax.text(x + w / 2, 3.72, label, ha="center", va="center", fontsize=7.2,
                color=INK, linespacing=1.45)
        ax.text(x + w / 2, 3.12, count, ha="center", va="center", fontsize=7.4,
                color=ACCENT, fontweight="bold")
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 3.51), (x + w + 0.19, 3.51),
                                         arrowstyle="-|>", mutation_scale=9,
                                         color=MUTED, linewidth=0.9))
        x += w + 0.21

    ax.text(0.35, 2.62, "Per-condition yield after gating", fontsize=7.6,
            color=ACCENT, fontweight="bold")
    conds = [("chronic kidney disease", "chronic_kidney_disease"),
             ("type 2 diabetes", "type_2_diabetes"),
             ("hypothyroidism", "hypothyroidism"),
             ("hepatitis", "hepatitis")]
    cx = 0.35
    for label, key in conds:
        ax.text(cx, 2.34, label, fontsize=6.8, color=INK)
        ax.text(cx, 2.12,
                f"indexed {int(g(f'corpus.indexed.{key}'))}   "
                f"items {int(g(f'dataset.items.{key}'))}   "
                f"documents {int(g(f'dataset.source_documents.{key}'))}",
                fontsize=6.6, color=MUTED, family="monospace")
        cx += 2.42

    corpus_rec = json.loads(open(STUDY_CORPUS_FILE).readline())
    rec_lines = [
        "## data/study/study_corpus.jsonl  — one record per QA pair",
        "{",
        f'  "focus":       "{corpus_rec["focus"][:34]}",',
        f'  "question":    "{corpus_rec["question"][:34]}",',
        f'  "qtype":       "{corpus_rec["qtype"]}",',
        f'  "source_file": "{corpus_rec["source_file"]}",',
        f'  "condition":   "{corpus_rec["condition"]}",',
        f'  "qa_id":       {corpus_rec["qa_id"]},',
        f'++  "item_key":    "{corpus_rec["item_key"]}"',
        "}",
        "## item_key is content-derived and survives resampling",
    ]
    meta = json.load(open(FAISS_META))
    m0 = meta[0] if isinstance(meta, list) else list(meta.values())[0]
    meta_lines = [
        "## data/faiss_index_study/metadata.json  — one per vector",
        "{",
        f'  "chunk_id":    "{m0["chunk_id"]}",',
        f'  "condition":   "{m0["condition"]}",',
        f'  "focus":       "{m0["focus"][:32]}",',
        f'  "qtype":       "{m0["qtype"]}",',
        f'!!  "fkgl":        {m0["fkgl"]:.2f},',
        f'  "idx":         {m0["idx"]}',
        "}",
        "!! every vector carries its own FKGL — this is what",
        "!! the readability-aware reranker ranks on",
    ]
    ph = max(panel_height(rec_lines), panel_height(meta_lines))
    frac = ph / fig.get_figheight()
    axr = fig.add_axes([0.038, 0.05, 0.44, frac])
    code_panel(axr, rec_lines, title="Knowledge base record")
    axm = fig.add_axes([0.518, 0.05, 0.444, frac])
    code_panel(axm, meta_lines, title="Vector metadata")

    fig.savefig(RESULTS_DIR / "15_figure_S1_knowledge_base.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── S2: prompt design ───────────────────────────────────────────────────
def figure_s2():
    def wrap(s, w=74):
        return textwrap.wrap(s, w) or [""]

    shared = ["## Held constant in EVERY configuration (experimental control)"]
    shared += wrap(PR.GROUNDING_AND_LENGTH_INSTRUCTION.replace("\n\n", " "))
    shared += ["", "## Grounding and length are identical across C1-C4, so a readability",
               "## difference cannot be a groundedness or length difference instead."]

    neutral = ["## prompt_conditioning = False   (C1, C2)", ""]
    neutral += wrap(PR.NEUTRAL_SYSTEM_PROMPT, 46)
    neutral += ["", "## no persona information reaches the generator"]

    cond = ["## prompt_conditioning = True   (C3, C4)", ""]
    cond += wrap(PR.NEUTRAL_SYSTEM_PROMPT, 46)
    cond += ["", "++ + literacy instruction, keyed on health_literacy:"]
    cond += ["++" + s for s in wrap(PR.LITERACY_INSTRUCTIONS["low"], 46)]

    tmpl = [
        "<shared grounding + length instruction>",
        "",
        "=== Retrieved Documents ===",
        "[Document 1] Topic: <focus>",
        "Q: <question>   A: <passage text>",
        f"...  up to TOP_K_FINAL = {TOP_K_FINAL} passages, selected by the reranker",
        "",
        "=== Question ===",
        "<the patient's question>",
        "",
        "=== Answer ===",
        "",
        f"## Reranker score = {ALPHA} x semantic similarity + {1 - ALPHA} x readability fit,",
        f"## where readability fit decays linearly to 0 at {int(MAX_DEV)} grades from target.",
        "!! Only C2 and C4 use the readability term; C1 and C3 rank on similarity alone.",
    ]

    h_shared = panel_height(shared)
    h_mid = max(panel_height(neutral), panel_height(cond))
    h_tmpl = panel_height(tmpl)
    gap = 0.16
    total = 0.12 + h_shared + gap + h_mid + gap + h_tmpl + 0.12
    fig = plt.figure(figsize=(9.2, total))

    y = 1 - (0.12 + h_shared) / total
    ax1 = fig.add_axes([0.03, y, 0.94, h_shared / total])
    code_panel(ax1, shared, title="Shared instruction block  (personalised_rag/prompts.py)")

    y -= (gap + h_mid) / total
    ax2 = fig.add_axes([0.03, y, 0.46, h_mid / total])
    code_panel(ax2, neutral, title="Neutral system prompt", title_color=MUTED)
    ax3 = fig.add_axes([0.51, y, 0.46, h_mid / total])
    code_panel(ax3, cond, title="Persona-conditioned system prompt", title_color=ACCENT)

    y -= (gap + h_tmpl) / total
    ax4 = fig.add_axes([0.03, y, 0.94, h_tmpl / total])
    code_panel(ax4, tmpl, title="User prompt template (all configurations)")

    fig.savefig(RESULTS_DIR / "15_figure_S2_prompt_design.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ── S3: worked example ──────────────────────────────────────────────────
def figure_s3():
    df = pd.read_csv(FULL_RESULTS_CSV)
    corpus = {}
    for line in open(STUDY_CORPUS_FILE):
        r = json.loads(line)
        corpus[r["qa_id"]] = r

    low = df[df.health_literacy == "low"]
    piv = low.pivot_table(index="item_id", columns="config",
                          values="readability_fit").dropna()
    item = (piv["C1_naive"] - piv["C3_prompt_only"]).idxmax()
    rec = corpus[item]

    head = [
        f"## condition: {rec['condition']}    focus: {rec['focus']}",
        "## persona: low health literacy, target reading grade 6",
        "",
        f"Q: {rec['question']}",
        "",
        "## Both configurations below retrieve identically (relevance-only ranking).",
        "!! The ONLY difference is the system prompt.",
    ]
    cols = []
    for cfg, label, colour in [
            ("C1_naive", "C1 naive — neutral system prompt", MUTED),
            ("C3_prompt_only", "C3 prompt-conditioned — literacy instruction added", ACCENT)]:
        row = df[(df.item_id == item) & (df.config == cfg)].iloc[0]
        body = textwrap.wrap(str(row["answer"]), 56)
        lines = [
            f"++FKGL {row['fkgl']:.2f}   fit {row['readability_fit']:.3f}   "
            f"{int(row['word_count'])} words",
            (f"!!target grade 6 — misses by {row['readability_fit']:.1f} grades"
             if row["readability_fit"] > 1 else
             f"++target grade 6 — within {row['readability_fit']:.2f} of target"),
            "",
        ] + body
        cols.append((lines, label, colour))

    h_head = panel_height(head)
    h_cols = max(panel_height(c[0]) for c in cols)
    gap = 0.16
    total = 0.12 + h_head + gap + h_cols + 0.12
    fig = plt.figure(figsize=(9.2, total))

    y = 1 - (0.12 + h_head) / total
    axq = fig.add_axes([0.03, y, 0.94, h_head / total])
    code_panel(axq, head, title="Worked example")

    y -= (gap + h_cols) / total
    for i, (lines, label, colour) in enumerate(cols):
        ax = fig.add_axes([0.03 + i * 0.485, y, 0.455, h_cols / total])
        code_panel(ax, lines, title=label, title_color=colour, size=6.1)

    fig.savefig(RESULTS_DIR / "15_figure_S3_worked_example.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return item, rec


def main() -> None:
    figure_s1()
    figure_s2()
    item, rec = figure_s3()

    CAPTIONS.write_text(
        "Figure S1. Knowledge base construction. The MedQuAD corpus is de-duplicated, "
        "matched to the four study conditions, gated for answer quality and source-document "
        "diversity, chunked and scored for Flesch-Kincaid grade level, then embedded into a "
        "FAISS index. Each indexed vector carries the grade level of its own passage, which "
        "is what the readability-aware reranker ranks on.\n\n"
        "Figure S2. Prompt construction across configurations. The grounding instruction and "
        "150-200 word band are held constant in every configuration so that a readability "
        "difference cannot instead be a groundedness or length difference. The literacy "
        "instruction is the only text that varies, and is added only when prompt conditioning "
        "is enabled.\n\n"
        f"Figure S3. Worked example (item {item}, {rec['condition']}, low health literacy). "
        "The same question and the same retrieved passages produce markedly different output "
        "under the neutral and persona-conditioned system prompts, with no change to "
        "retrieval.\n"
    )
    print("figures written:")
    for f in sorted(RESULTS_DIR.glob("15_figure_S*.png")):
        print(f"  {f.name}  ({f.stat().st_size/1024:.0f} KB)")
    print(f"  captions -> {CAPTIONS.name}")


if __name__ == "__main__":
    main()
