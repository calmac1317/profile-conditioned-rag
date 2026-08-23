"""
Stratified seeded persona generation.

Profile space is the cross-product {config.CONDITIONS} x {health_literacy} x
{comorbidity} (config.CONDITIONS x config.LITERACY_LEVELS x
config.COMORBIDITY_LEVELS). Cell count is derived, not hardcoded here (16
cells with the current 4 conditions; was 20 under the original 5 -- see
config.py's CONDITIONS comment). Equal personas per cell.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import TypedDict

from personalised_rag.config import (
    CONDITIONS,
    LITERACY_LEVELS,
    COMORBIDITY_LEVELS,
    TARGET_GRADE,
    SEED,
    PERSONAS_FILE,
    FULL_ITEMS_PER_CELL,
)

# Age is drawn independently of health_literacy (chronic-disease population,
# no age-literacy correlation baked in) so it cannot act as a confound for the
# readability_fit outcome, which is only supposed to depend on the
# literacy-driven target_grade.
AGE_RANGE = (40, 85)


class Persona(TypedDict):
    persona_id: str
    condition: str
    health_literacy: str
    comorbidities: str
    age: int
    target_grade: int


def _condition_slug(condition: str) -> str:
    return condition.lower().replace(" ", "_")


def _cell_seed(seed: int, condition: str, literacy: str, comorbidity: str) -> int:
    """
    Independent deterministic seed per cell, derived from a stable hash of
    (seed, condition, literacy, comorbidity) rather than sharing one RNG
    stream across all cells. This means a smaller n_per_cell run (the pilot's
    1) reproduces an exact prefix of a larger run's (the full run's 10) draws
    *for every individual cell*, regardless of how many other cells or in
    what order they're generated -- the pilot's personas are a genuine subset
    of the full-run pool. A single shared RNG advanced across cells would not
    have this property: drawing more items in one cell shifts the stream
    position for every later cell.
    """
    key = f"{seed}|{condition}|{literacy}|{comorbidity}"
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)


def _cells_per_condition(total_items: int, n_cells: int) -> list[int]:
    """Split `total_items` across `n_cells` as evenly as possible, remainder
    to the earliest cells. Used only when a condition cannot fill every cell
    to n_per_cell -- heart failure yields 11 items at the 3-per-document cap,
    which becomes 3/3/3/2 rather than a uniform 5/5/5/5."""
    base, extra = divmod(total_items, n_cells)
    return [base + (1 if i < extra else 0) for i in range(n_cells)]


def generate_personas(
    n_per_cell: int = FULL_ITEMS_PER_CELL,
    seed: int = SEED,
    items_per_condition: dict[str, int] | None = None,
) -> list[Persona]:
    """Deterministic given (n_per_cell, seed). See `_cell_seed` for why each
    cell draws from its own independent RNG stream.

    `items_per_condition` overrides n_per_cell for conditions that cannot fill
    every cell, so the persona count per condition matches the item count
    pair_personas_with_items() will line them up against. Cells stay on their
    own seeded streams either way, so a condition taking fewer personas does
    not shift any other cell's draws."""
    personas: list[Persona] = []
    n_cells = len(LITERACY_LEVELS) * len(COMORBIDITY_LEVELS)
    for condition in CONDITIONS:
        if items_per_condition is not None and condition in items_per_condition:
            cell_counts = _cells_per_condition(items_per_condition[condition], n_cells)
        else:
            cell_counts = [n_per_cell] * n_cells
        cell_idx = 0
        for literacy in LITERACY_LEVELS:
            for comorbidity in COMORBIDITY_LEVELS:
                rng = random.Random(_cell_seed(seed, condition, literacy, comorbidity))
                take = cell_counts[cell_idx]
                cell_idx += 1
                for i in range(take):
                    age = rng.randint(*AGE_RANGE)
                    persona_id = (
                        f"{_condition_slug(condition)}__{literacy}__{comorbidity}__{i:02d}"
                    )
                    personas.append(
                        Persona(
                            persona_id=persona_id,
                            condition=condition,
                            health_literacy=literacy,
                            comorbidities=comorbidity,
                            age=age,
                            target_grade=TARGET_GRADE[literacy],
                        )
                    )
    return personas


def save_personas(personas: list[Persona], path: Path = PERSONAS_FILE) -> None:
    with open(path, "w") as f:
        json.dump(personas, f, indent=2)


def load_personas(path: Path = PERSONAS_FILE) -> list[Persona]:
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    personas = generate_personas(n_per_cell=FULL_ITEMS_PER_CELL, seed=SEED)
    save_personas(personas)
    print(
        f"Generated {len(personas)} personas "
        f"({FULL_ITEMS_PER_CELL} per cell x {len(CONDITIONS)} conditions x "
        f"{len(LITERACY_LEVELS)} literacy x {len(COMORBIDITY_LEVELS)} comorbidity) "
        f"-> {PERSONAS_FILE}"
    )
