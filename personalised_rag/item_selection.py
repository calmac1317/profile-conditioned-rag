"""
Shared item-selection logic for the pilot and full experimental runs: picks
n_per_cell distinct QA items per (condition, literacy, comorbidity) cell --
i.e. n_per_cell * len(LITERACY_LEVELS) * len(COMORBIDITY_LEVELS) distinct
items per condition -- and pairs each item 1:1 with a persona from
personas.generate_personas(n_per_cell, seed) in the same cell-iteration
order.
"""

from __future__ import annotations

import json
import random

from personalised_rag.config import (
    SEED,
    STUDY_CORPUS_FILE,
    CONDITIONS,
    LITERACY_LEVELS,
    COMORBIDITY_LEVELS,
    MAX_QA_PER_SOURCE_DOC,
)


def _cap_by_source_doc(records: list[dict], cap: int, rng: random.Random) -> list[dict]:
    """Keep at most `cap` QA pairs per source document.

    MedQuAD holds several QA pairs per document; without this, the sample
    concentrates on whichever documents are QA-rich, and items sharing a
    document are not independent (shared retrieved chunks, shared source
    reading level). Which `cap` survive is drawn from `rng` rather than taken
    in file order, so the retained pairs aren't biased toward whichever qtype
    happens to be listed first in the XML."""
    by_doc: dict[str, list[dict]] = {}
    for r in records:
        by_doc.setdefault(r.get("source_file", ""), []).append(r)
    kept: list[dict] = []
    for source_file in sorted(by_doc):  # sorted => independent of dict order
        group = by_doc[source_file][:]
        rng.shuffle(group)
        kept.extend(group[:cap])
    return kept


def select_items_by_condition(
    n_per_cell: int, seed: int = SEED, run_label: str = "run"
) -> dict[str, list[dict]]:
    """Independent per-condition seeded sample (not one shared RNG stream
    across conditions), same reasoning as personas._cell_seed and
    01_build_index.py's stratified sample: one condition's item selection
    can't be perturbed by another condition's pool size. `run_label`
    (e.g. "pilot", "full") keeps different runs' item pools on independent
    RNG streams so they don't have to avoid overlapping by construction."""
    corpus = [json.loads(l) for l in open(STUDY_CORPUS_FILE) if l.strip()]
    by_condition: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    for r in corpus:
        by_condition[r["condition"]].append(r)

    n_needed = n_per_cell * len(LITERACY_LEVELS) * len(COMORBIDITY_LEVELS)
    selected: dict[str, list[dict]] = {}
    for condition in CONDITIONS:
        rng = random.Random(f"{seed}|{run_label}_items|{condition}")
        # Cap first, then sample: capping the pool is what makes the drawn
        # items independent, so it has to constrain the draw rather than
        # trim it afterwards.
        pool = _cap_by_source_doc(by_condition[condition], MAX_QA_PER_SOURCE_DOC, rng)
        n_docs = len({r.get("source_file", "") for r in pool})
        take = min(n_needed, len(pool))
        if take < n_needed:
            # Take what's available rather than fail -- heart failure has only
            # 5 source documents in the whole condition-matched corpus, so at
            # cap=3 it tops out at 11 items and no seed or pool size changes
            # that. Same WARNING-and-continue handling as stratified_sample().
            print(
                f"  WARNING: {condition!r} yields only {len(pool)} items at "
                f"cap {MAX_QA_PER_SOURCE_DOC}/document ({n_docs} documents "
                f"available) -- need {n_needed} for n_per_cell={n_per_cell}. "
                f"Taking {take}; this condition's cells will be unbalanced."
            )
        selected[condition] = rng.sample(pool, take)
        n_docs_drawn = len({r.get("source_file", "") for r in selected[condition]})
        print(
            f"  {condition:<24} {take} items spanning {n_docs_drawn} source "
            f"documents (pool: {len(pool)} items / {n_docs} documents)"
        )
    return selected


def pair_personas_with_items(
    personas: list[dict], items_by_condition: dict[str, list[dict]]
) -> list[tuple[dict, dict]]:
    """personas must be in generate_personas' fixed cell-iteration order
    (condition, then literacy, then comorbidity); items_by_condition[condition]
    must have exactly n_per_cell items per (literacy, comorbidity)
    combination in that same order, so a per-condition running index lines
    each persona up with a distinct item."""
    cursor = {c: 0 for c in items_by_condition}
    pairs = []
    for persona in personas:
        condition = persona["condition"]
        item = items_by_condition[condition][cursor[condition]]
        cursor[condition] += 1
        pairs.append((persona, item))
    return pairs
