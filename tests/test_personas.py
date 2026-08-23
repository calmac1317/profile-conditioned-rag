"""Tests for personalised_rag/personas.py."""

from personalised_rag import personas as p
from personalised_rag.config import (
    CONDITIONS,
    LITERACY_LEVELS,
    COMORBIDITY_LEVELS,
    TARGET_GRADE,
    N_CELLS,
)


class TestStratification:
    def test_total_count_is_n_per_cell_times_cells(self):
        n_per_cell = 3
        result = p.generate_personas(n_per_cell=n_per_cell, seed=42)
        assert len(result) == n_per_cell * N_CELLS

    def test_equal_personas_per_cell(self):
        n_per_cell = 4
        result = p.generate_personas(n_per_cell=n_per_cell, seed=42)
        counts = {}
        for persona in result:
            cell = (persona["condition"], persona["health_literacy"], persona["comorbidities"])
            counts[cell] = counts.get(cell, 0) + 1
        assert len(counts) == N_CELLS
        assert all(c == n_per_cell for c in counts.values())

    def test_all_conditions_literacy_comorbidity_covered(self):
        result = p.generate_personas(n_per_cell=1, seed=42)
        assert {r["condition"] for r in result} == set(CONDITIONS)
        assert {r["health_literacy"] for r in result} == set(LITERACY_LEVELS)
        assert {r["comorbidities"] for r in result} == set(COMORBIDITY_LEVELS)

    def test_persona_ids_unique(self):
        result = p.generate_personas(n_per_cell=5, seed=42)
        ids = [r["persona_id"] for r in result]
        assert len(ids) == len(set(ids))

    def test_target_grade_matches_literacy(self):
        result = p.generate_personas(n_per_cell=2, seed=42)
        for persona in result:
            assert persona["target_grade"] == TARGET_GRADE[persona["health_literacy"]]


class TestReproducibility:
    def test_same_seed_same_output(self):
        a = p.generate_personas(n_per_cell=3, seed=42)
        b = p.generate_personas(n_per_cell=3, seed=42)
        assert a == b

    def test_different_seed_different_ages(self):
        a = p.generate_personas(n_per_cell=3, seed=42)
        b = p.generate_personas(n_per_cell=3, seed=7)
        ages_a = [x["age"] for x in a]
        ages_b = [x["age"] for x in b]
        assert ages_a != ages_b

    def test_pilot_is_prefix_of_full_run_per_cell(self):
        # SEED=42, pilot n_per_cell=1 must reproduce the first draw of the
        # full run's n_per_cell=10 for every cell (independent per-cell RNG
        # streams -- see personas._cell_seed).
        pilot = p.generate_personas(n_per_cell=1, seed=42)
        full = p.generate_personas(n_per_cell=10, seed=42)

        full_first_per_cell = {}
        for persona in full:
            cell = (persona["condition"], persona["health_literacy"], persona["comorbidities"])
            full_first_per_cell.setdefault(cell, persona)

        for persona in pilot:
            cell = (persona["condition"], persona["health_literacy"], persona["comorbidities"])
            assert persona["age"] == full_first_per_cell[cell]["age"]


class TestAgeRange:
    def test_ages_within_configured_range(self):
        result = p.generate_personas(n_per_cell=5, seed=42)
        for persona in result:
            assert p.AGE_RANGE[0] <= persona["age"] <= p.AGE_RANGE[1]


class TestSaveLoadRoundtrip:
    def test_roundtrip(self, tmp_path):
        path = tmp_path / "personas.json"
        original = p.generate_personas(n_per_cell=2, seed=42)
        p.save_personas(original, path=path)
        loaded = p.load_personas(path=path)
        assert loaded == original
