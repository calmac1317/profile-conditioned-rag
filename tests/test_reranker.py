"""
Tests for personalised_rag/reranker.py.

The critical property (per the build order): low-literacy personas must
retrieve lower-FKGL passages than high-literacy personas for the *same*
candidate pool and query. If this fails, nothing downstream (pipeline,
pilot, H1) can produce a meaningful result.
"""

import pytest

from personalised_rag.reranker import (
    ReadabilityReranker,
    plain_top_k,
    _min_max_normalise,
    _readability_term,
)
from personalised_rag.config import TARGET_GRADE, TOP_K_FINAL, ALPHA, MAX_DEV


def make_candidate_pool() -> list[dict]:
    """20 synthetic candidates spanning a wide FKGL range (grade 2 to grade
    18) with varying similarity, so both the relevance and readability terms
    have real work to do."""
    pool = []
    for i in range(20):
        pool.append(
            {
                "idx": i,
                "similarity": 0.5 + 0.02 * i,  # 0.50 .. 0.88, monotonic increasing
                "fkgl": 2.0 + i,  # 2 .. 21, monotonic increasing
            }
        )
    return pool


class TestManipulationCheck:
    """The property the whole study depends on."""

    def test_low_literacy_retrieves_lower_fkgl_than_high_literacy(self):
        pool = make_candidate_pool()
        reranker = ReadabilityReranker()

        low_result = reranker.rerank(pool, target_grade=TARGET_GRADE["low"])
        high_result = reranker.rerank(pool, target_grade=TARGET_GRADE["high"])

        low_mean_fkgl = sum(c["fkgl"] for c in low_result) / len(low_result)
        high_mean_fkgl = sum(c["fkgl"] for c in high_result) / len(high_result)

        assert low_mean_fkgl < high_mean_fkgl

    def test_rerank_returns_top_k_final(self):
        pool = make_candidate_pool()
        reranker = ReadabilityReranker()
        result = reranker.rerank(pool, target_grade=TARGET_GRADE["low"])
        assert len(result) == TOP_K_FINAL

    def test_reranked_docs_are_close_to_target_grade(self):
        # With ALPHA=0.5 giving real weight to readability fit, the reranked
        # top-5 should cluster near the target grade, not just take the
        # highest-similarity docs regardless of fkgl.
        pool = make_candidate_pool()
        reranker = ReadabilityReranker()
        target = TARGET_GRADE["low"]  # 6
        result = reranker.rerank(pool, target_grade=target)
        mean_fkgl = sum(c["fkgl"] for c in result) / len(result)
        # Highest-similarity-only top-5 would be fkgl 17-21 (mean ~19); the
        # readability-conditioned result must land far closer to 6 than that.
        assert abs(mean_fkgl - target) < abs(19 - target)


class TestScoreFormula:
    def test_readability_term_is_one_at_exact_match(self):
        assert _readability_term(6.0, 6.0, MAX_DEV) == 1.0

    def test_readability_term_decays_linearly(self):
        # deviation = 4, MAX_DEV = 8 -> term = 1 - 4/8 = 0.5
        assert _readability_term(10.0, 6.0, 8.0) == pytest.approx(0.5)

    def test_readability_term_floors_at_zero_beyond_max_dev(self):
        assert _readability_term(30.0, 6.0, 8.0) == 0.0

    def test_min_max_normalise_handles_ties(self):
        assert _min_max_normalise([0.5, 0.5, 0.5]) == [1.0, 1.0, 1.0]

    def test_min_max_normalise_spans_zero_to_one(self):
        result = _min_max_normalise([0.2, 0.5, 0.8])
        assert result[0] == pytest.approx(0.0)
        assert result[-1] == pytest.approx(1.0)

    def test_score_candidates_hand_computed(self):
        # Two candidates, ALPHA=0.5, MAX_DEV=8, target=6.
        # A: sim=0.2 (norm 0.0), fkgl=6  -> readability_term=1.0 -> score=0.5*0.0+0.5*1.0=0.5
        # B: sim=0.8 (norm 1.0), fkgl=14 -> deviation=8, readability_term=0.0 -> score=0.5*1.0+0.5*0.0=0.5
        candidates = [
            {"idx": "A", "similarity": 0.2, "fkgl": 6.0},
            {"idx": "B", "similarity": 0.8, "fkgl": 14.0},
        ]
        reranker = ReadabilityReranker(alpha=0.5, max_dev=8.0)
        scored = reranker.score_candidates(candidates, target_grade=6.0)
        scores = {c["idx"]: s for c, s in scored}
        assert scores["A"] == pytest.approx(0.5)
        assert scores["B"] == pytest.approx(0.5)


class TestPlainTopK:
    def test_plain_top_k_is_a_slice_not_a_rerank(self):
        pool = make_candidate_pool()  # already similarity-sorted ascending in this fixture
        # plain_top_k must NOT reorder -- it takes candidates in the order given.
        result = plain_top_k(pool, top_k=5)
        assert result == pool[:5]

    def test_plain_top_k_respects_top_k_final_default(self):
        pool = make_candidate_pool()
        assert len(plain_top_k(pool)) == TOP_K_FINAL


class TestEmptyInput:
    def test_rerank_empty_pool(self):
        reranker = ReadabilityReranker()
        assert reranker.rerank([], target_grade=6.0) == []

    def test_plain_top_k_empty_pool(self):
        assert plain_top_k([]) == []
