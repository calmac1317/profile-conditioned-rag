#!/usr/bin/env python3
"""
09_appendix4_personas_pdf.py -- Render data/study/personas.json into a
formatted Appendix 4 PDF documenting the synthetic persona schema and ten
representative examples.

Everything in this document is sourced from real project state -- nothing
is invented. In particular:

  - comorbidities is a binary flag ("none" / "one_or_more"), not a list of
    named conditions -- the schema and cards reflect that.
  - There is no per-persona reading_ability / vocabulary_familiarity /
    educational_background field anywhere in the pipeline. The persona
    cards instead quote the actual literacy-conditioning instruction text
    the system sends to the LLM per literacy level
    (personalised_rag/prompts.py:LITERACY_INSTRUCTIONS), which is the real
    mechanism by which "reading ability" is operationalised.
  - Example queries are real questions pulled from
    results/run_<RUN_ID>/03_full_results.csv by persona_id, not invented.
  - personas.json holds 80 personas (5 per of the 16 condition x literacy x
    comorbidity cells), generated directly by personalised_rag/personas.py
    at FULL_ITEMS_PER_CELL=5 -- there is no larger candidate pool that gets
    subsampled; every persona in the file was used in the main experimental
    run (N=320 generations = 80 personas x 4 system configurations). This
    script draws Section 4 examples from the full set, since every persona
    has a real recorded example query.

Run from the project root: ./venv/bin/python3 scripts/09_appendix4_personas_pdf.py
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from personalised_rag.config import PERSONAS_FILE, FULL_RESULTS_CSV, RESULTS_DIR, SEED, TARGET_GRADE  # noqa: E402
from personalised_rag.prompts import LITERACY_INSTRUCTIONS  # noqa: E402

OUTPUT_PDF = RESULTS_DIR / "09_appendix_4_personas.pdf"

AUTHOR = "Calum MacDonald (W16009932)"
TITLE = "Appendix 4: Synthetic Persona Schema and Representative Examples"
SUBTITLE = "Profile-Conditioned RAG for Personalised Chronic Disease Self-Management"

CONDITION_DISPLAY = {
    "chronic kidney disease": "Chronic Kidney Disease",
    "type 2 diabetes": "Type 2 Diabetes",
    "hypothyroidism": "Hypothyroidism",
    "hepatitis": "Hepatitis",
}
CONDITION_ORDER = list(CONDITION_DISPLAY.keys())
LITERACY_ORDER = ["high", "low"]


# ── Data loading ──────────────────────────────────────────────────────────

def load_personas() -> list[dict]:
    if not PERSONAS_FILE.exists():
        raise FileNotFoundError(f"Cannot find {PERSONAS_FILE}. Run personalised_rag/personas.py first.")
    try:
        with open(PERSONAS_FILE) as f:
            personas = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"{PERSONAS_FILE} is not valid JSON: {e}") from e

    required = {"persona_id", "condition", "health_literacy", "comorbidities", "age", "target_grade"}
    missing = required - set(personas[0].keys()) if personas else required
    if missing:
        raise ValueError(f"Persona records are missing expected field(s): {missing}")
    return personas


def load_example_queries() -> dict[str, str]:
    """persona_id -> a real question asked for that persona in the actual run."""
    if not FULL_RESULTS_CSV.exists():
        raise FileNotFoundError(f"Cannot find {FULL_RESULTS_CSV}. Needed for real example queries.")
    df = pd.read_csv(FULL_RESULTS_CSV)
    # Multiple rows per persona_id (one per config) share the same question;
    # first-per-persona is representative.
    return df.drop_duplicates("persona_id").set_index("persona_id")["question"].to_dict()


def select_representative_personas(personas: list[dict], example_queries: dict[str, str], seed: int) -> list[dict]:
    """2 per condition (1 high-literacy, 1 low-literacy), drawn only from
    personas that have a real example query, so every card is fully authentic."""
    rng = random.Random(seed)
    used = [p for p in personas if p["persona_id"] in example_queries]

    selected = []
    for condition in CONDITION_ORDER:
        for literacy in LITERACY_ORDER:
            cell = [p for p in used if p["condition"] == condition and p["health_literacy"] == literacy]
            if not cell:
                raise ValueError(f"No used persona found for condition={condition!r}, literacy={literacy!r}.")
            selected.append(rng.choice(sorted(cell, key=lambda p: p["persona_id"])))
    return selected


# ── Styles ────────────────────────────────────────────────────────────────

styles = getSampleStyleSheet()
STYLE_TITLE = ParagraphStyle("TitlePage", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=26, spaceAfter=14)
STYLE_SUBTITLE = ParagraphStyle("Subtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=13, leading=18, alignment=1, spaceAfter=10)
STYLE_META = ParagraphStyle("Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=16, alignment=1)
STYLE_H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=6, spaceAfter=12)
STYLE_H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=16, spaceBefore=10, spaceAfter=6)
STYLE_BODY = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15.5, spaceAfter=8)
STYLE_BULLET = ParagraphStyle("Bullet", parent=STYLE_BODY, leftIndent=16, bulletIndent=4, spaceAfter=4)
STYLE_CODE = ParagraphStyle("Code", parent=styles["Normal"], fontName="Courier", fontSize=9, leading=12.5)
STYLE_CARD_LABEL = ParagraphStyle("CardLabel", parent=STYLE_BODY, fontName="Helvetica-Bold", fontSize=11, spaceAfter=2)
STYLE_CARD_BODY = ParagraphStyle("CardBody", parent=STYLE_BODY, fontSize=10.5, leading=14, spaceAfter=5)
STYLE_NOTE = ParagraphStyle("Note", parent=STYLE_BODY, fontName="Helvetica-Oblique", fontSize=9.5, textColor=colors.grey)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.drawCentredString(A4[0] / 2, 0.5 * inch, str(canvas.getPageNumber()))
    canvas.restoreState()


# ── Section builders ──────────────────────────────────────────────────────

def build_title_page() -> list:
    return [
        Spacer(1, 2.2 * inch),
        Paragraph(TITLE, STYLE_TITLE),
        Paragraph(SUBTITLE, STYLE_SUBTITLE),
        Spacer(1, 0.6 * inch),
        Paragraph(AUTHOR, STYLE_META),
        Paragraph(date.today().strftime("%d %B %Y"), STYLE_META),
        PageBreak(),
    ]


def build_methodology_section(personas: list[dict], n_used: int) -> list:
    n_cells = len(CONDITION_ORDER) * len(LITERACY_ORDER) * 2  # x comorbidity levels
    per_cell = len(personas) // n_cells

    body = [
        Paragraph("Persona Generation Methodology", STYLE_H1),
        Paragraph(
            "All personas are synthetic: no real patient data was collected or used at any stage. "
            "Personas were generated deterministically by "
            "<font face='Courier'>personalised_rag/personas.py</font>, using Python's "
            "<font face='Courier'>random.Random</font> seeded per stratification cell rather than a single "
            f"shared stream, with a fixed base seed of <b>SEED = {SEED}</b>. Each cell's seed is derived from "
            "a SHA-256 hash of (seed, condition, literacy, comorbidity), which guarantees that a smaller run "
            "reproduces an exact prefix of a larger run's draws for every cell independently -- the pilot "
            "run's personas are therefore a genuine subset of the full run's pool, not a separately-drawn sample.",
            STYLE_BODY,
        ),
        Paragraph(
            f"The profile space is stratified across three factors: {len(CONDITION_ORDER)} chronic conditions, "
            f"{len(LITERACY_ORDER)} health-literacy levels, and 2 comorbidity levels (\"none\" / \"one_or_more\"), "
            f"giving {n_cells} strata. Each stratum contains an equal number of personas "
            f"({per_cell} per cell &times; {n_cells} cells = {len(personas)} total in personas.json).",
            STYLE_BODY,
        ),
        Paragraph(
            "There is no training or learning step: persona attributes are assigned by fixed rule from the "
            "stratum definition (condition, health_literacy, comorbidities, and the resulting target_grade), "
            "with only <font face='Courier'>age</font> drawn at random (uniform, 40-85) -- and drawn "
            "independently of health_literacy specifically so that age cannot act as a confound for the "
            "readability_fit outcome, which should only track the literacy-driven target reading grade.",
            STYLE_BODY,
        ),
        Paragraph(
            f"All {len(personas)} personas in personas.json were used directly in the main experimental run "
            f"reported in the Results chapter (N={n_used * 4} generations = {n_used} personas &times; 4 system "
            "configurations): personas.py generates exactly FULL_ITEMS_PER_CELL personas per stratification "
            "cell directly, with no larger candidate pool subsampled down afterwards. Every persona therefore "
            "has a real recorded example query, and Section 4 draws its examples from the full set.",
            STYLE_BODY,
        ),
        Paragraph(
            "<b>Rationale.</b> Synthetic personas allow the literacy manipulation to be studied under full "
            "experimental control -- every condition, literacy level, and comorbidity combination is populated "
            "by construction, and every persona is reproducible from its seed -- without any of the privacy, "
            "consent, or ethical-approval burden that real patient profiles would introduce.",
            STYLE_BODY,
        ),
        PageBreak(),
    ]
    return body


def build_schema_section(example_persona: dict) -> list:
    schema_lines = [
        "{",
        f'  "persona_id": "{example_persona["persona_id"]}",',
        "      # format: <condition_slug>__<literacy>__<comorbidity>__<2-digit index>",
        f'  "condition": "{example_persona["condition"]}",',
        "      # one of: chronic kidney disease, type 2 diabetes, hypothyroidism,",
        "      #          hepatitis",
        f'  "health_literacy": "{example_persona["health_literacy"]}",',
        "      # \"low\" or \"high\" -- the manipulated variable this study measures",
        f'  "comorbidities": "{example_persona["comorbidities"]}",',
        "      # \"none\" or \"one_or_more\" -- a binary flag only; the pipeline does",
        "      # NOT record which specific comorbid condition(s) are present",
        f'  "age": {example_persona["age"]},',
        "      # uniform random, 40-85; drawn independently of health_literacy",
        "      # so age cannot confound the readability outcome",
        f'  "target_grade": {example_persona["target_grade"]}',
        "      # fixed by health_literacy: 6 (low) or 12 (high) -- see",
        "      # personalised_rag/config.py:TARGET_GRADE",
        "}",
    ]
    # Escape first -- these lines contain literal "<...>" placeholder syntax
    # (e.g. "<condition_slug>") that reportlab's Paragraph would otherwise
    # try to parse as markup tags and silently drop.
    escaped_lines = [xml_escape(l).replace(" ", "&nbsp;") for l in schema_lines]
    schema_para = Paragraph("<br/>".join(escaped_lines), STYLE_CODE)

    return [
        Paragraph("Persona Data Schema", STYLE_H1),
        Paragraph(
            "The schema below is a real record from data/study/personas.json (not a constructed example), "
            "annotated field-by-field.",
            STYLE_BODY,
        ),
        Table([[schema_para]], colWidths=[6.3 * inch], style=TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#888888")),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F4F4")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])),
        PageBreak(),
    ]


def build_persona_card(persona: dict, example_query: str) -> Table:
    literacy_label = "High" if persona["health_literacy"] == "high" else "Low"
    comorbidity_label = "None" if persona["comorbidities"] == "none" else "One or more (unspecified)"
    instruction = xml_escape(LITERACY_INSTRUCTIONS[persona["health_literacy"]])
    persona_id = xml_escape(persona["persona_id"])
    condition = xml_escape(CONDITION_DISPLAY[persona["condition"]])
    # example_query is real free-text pulled from the source dataset and may
    # contain characters (<, >, &) that reportlab's Paragraph would otherwise
    # misparse as markup.
    query = xml_escape(example_query)

    rows = [
        [Paragraph(f"Persona ID: {persona_id}", STYLE_CARD_LABEL)],
        [Paragraph(f"Condition: {condition}", STYLE_CARD_LABEL)],
        [Paragraph(f"Health Literacy: {literacy_label} (Grade {persona['target_grade']} target)", STYLE_CARD_LABEL)],
        [Paragraph(f"<b>Age:</b> {persona['age']}", STYLE_CARD_BODY)],
        [Paragraph(f"<b>Comorbidities:</b> {comorbidity_label}", STYLE_CARD_BODY)],
        [Paragraph(f"<b>Literacy-conditioning instruction given to the model:</b> “{instruction}”", STYLE_CARD_BODY)],
        [Paragraph(f"<b>Example query (from the experimental run):</b> “{query}”", STYLE_CARD_BODY)],
    ]
    return Table(rows, colWidths=[6.3 * inch], style=TableStyle([
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#4472C4")),
        ("BACKGROUND", (0, 0), (0, 2), colors.HexColor("#DCE6F5")),
        ("BACKGROUND", (0, 3), (-1, -1), colors.HexColor("#FAFAFA")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 2), (-1, 2), 0.5, colors.HexColor("#4472C4")),
    ]))


def build_examples_section(selected: list[dict], example_queries: dict[str, str]) -> list:
    body = [
        Paragraph(f"Representative Example Personas ({len(selected)} selected from full set)", STYLE_H1),
        Paragraph(
            f"Two personas per condition (one high-literacy, one low-literacy), selected with a seeded random "
            f"draw (seed={SEED}) from the personas used in the main experimental run, so "
            "every example query below is real.",
            STYLE_BODY,
        ),
    ]
    for persona in selected:
        card = build_persona_card(persona, example_queries[persona["persona_id"]])
        body.append(KeepTogether([card, Spacer(1, 12)]))
    body.append(PageBreak())
    return body


def build_stratification_section(personas: list[dict], n_used: int) -> list:
    from collections import Counter

    by_condition = Counter(p["condition"] for p in personas)
    by_literacy = Counter(p["health_literacy"] for p in personas)
    by_comorbidity = Counter(p["comorbidities"] for p in personas)

    cond_rows = [["Condition", "N personas"]] + [
        [CONDITION_DISPLAY[c], str(by_condition[c])] for c in CONDITION_ORDER
    ] + [["Total", str(len(personas))]]

    lit_rows = [["Health Literacy", "N personas"]] + [
        [lvl.capitalize(), str(by_literacy[lvl])] for lvl in LITERACY_ORDER
    ]

    comorb_rows = [["Comorbidity Status", "N personas"]] + [
        ["None", str(by_comorbidity["none"])],
        ["One or more", str(by_comorbidity["one_or_more"])],
    ]

    def styled_table(rows, col_widths):
        return Table(rows, colWidths=col_widths, style=TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9D9D9")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))

    return [
        Paragraph("Persona Distribution by Stratification Variables", STYLE_H1),
        styled_table(cond_rows, [3.5 * inch, 1.5 * inch]),
        Spacer(1, 14),
        styled_table(lit_rows, [3.5 * inch, 1.5 * inch]),
        Spacer(1, 14),
        styled_table(comorb_rows, [3.5 * inch, 1.5 * inch]),
        Spacer(1, 14),
        Paragraph(
            f"Note: all {len(personas)} personas listed above (5 per cell, generated directly -- no larger "
            f"candidate pool) were used to generate the N={n_used * 4} experimental outputs reported in the "
            "Results chapter.",
            STYLE_NOTE,
        ),
        Paragraph("All personas are synthetic and do not represent actual patients.", STYLE_NOTE),
    ]


def main() -> None:
    personas = load_personas()
    print(f"Loaded {len(personas)} personas from {PERSONAS_FILE}")

    example_queries = load_example_queries()
    n_used = len(example_queries)
    print(f"{n_used} of {len(personas)} personas have a real example query from the experimental run")

    selected = select_representative_personas(personas, example_queries, seed=SEED)
    print(f"\nSelected {len(selected)} representative personas:")
    for p in selected:
        print(f"  {p['persona_id']}  ({CONDITION_DISPLAY[p['condition']]}, {p['health_literacy']}-literacy)")

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF), pagesize=A4,
        leftMargin=1 * inch, rightMargin=1 * inch, topMargin=1 * inch, bottomMargin=1 * inch,
        title=TITLE, author=AUTHOR,
    )

    story: list = []
    story += build_title_page()
    story += build_methodology_section(personas, n_used)
    story += build_schema_section(next(p for p in personas if p["persona_id"] in example_queries))
    story += build_examples_section(selected, example_queries)
    story += build_stratification_section(personas, n_used)

    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    page_count = len(PdfReader(str(OUTPUT_PDF)).pages)
    print("\nPDF created successfully")
    print(f"  Path: {OUTPUT_PDF}")
    print(f"  Pages: {page_count}")


if __name__ == "__main__":
    main()
