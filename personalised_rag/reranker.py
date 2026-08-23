"""
Retrieval conditioning: retrieve-then-rerank by readability fit.

Implemented as a plain Python class rather than a LlamaIndex NodePostprocessor
-- this project's stack has never had LlamaIndex installed (it's hand-rolled
FAISS + OpenAI client calls throughout), and adding a new heavy dependency to
an Intel Mac / Python 3.9 venv this close to the submission deadline was
judged not worth the risk. The class still has the same shape a
NodePostprocessor would (take candidate nodes + a query-time parameter,
return a reduced/reordered list), so porting it later is mechanical if ever
needed.

Readability is NOT baked into the embedding (config.py, ALPHA docstring):
this reranks a semantically-retrieved candidate pool, it doesn't change what
"relevant" means.
"""

from __future__ import annotations

from typing import TypedDict

from personalised_rag.config import ALPHA, MAX_DEV, TOP_K_FINAL


class Candidate(TypedDict, total=False):
    idx: int
    similarity: float  # cosine similarity from FAISS (IndexFlatIP, normalised vectors)
    fkgl: float


def _min_max_normalise(values: list[float]) -> list[float]:
    """Min-max normalise within the candidate set. If every candidate has the
    same similarity (a degenerate top-20 pool), no candidate is penalised
    relative to another on the relevance term -- all get 1.0."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def _readability_term(doc_fkgl: float, target_grade: float, max_dev: float) -> float:
    """1 - min(|fkgl_doc - target|/MAX_DEV, 1.0): 1.0 for an exact grade
    match, decaying linearly to 0.0 once the gap reaches MAX_DEV grades.
    Capped at 0 (not negative) because a document that's already unusably
    mismatched shouldn't be pushed to the bottom by *how much* worse it is --
    beyond MAX_DEV, further deviation carries no extra ranking information."""
    deviation = abs(doc_fkgl - target_grade)
    return 1.0 - min(deviation / max_dev, 1.0)


class ReadabilityReranker:
    """Retrieve-then-rerank: takes a top-K (K=20) semantically-retrieved
    candidate pool and reorders it by a combined relevance + readability-fit
    score, returning the top TOP_K_FINAL (5)."""

    def __init__(self, alpha: float = ALPHA, max_dev: float = MAX_DEV):
        self.alpha = alpha
        self.max_dev = max_dev

    def score_candidates(
        self, candidates: list[Candidate], target_grade: float
    ) -> list[tuple[Candidate, float]]:
        sims = [c["similarity"] for c in candidates]
        sim_norms = _min_max_normalise(sims)
        scored = []
        for candidate, sim_norm in zip(candidates, sim_norms):
            readability_term = _readability_term(candidate["fkgl"], target_grade, self.max_dev)
            score = self.alpha * sim_norm + (1 - self.alpha) * readability_term
            scored.append((candidate, score))
        return scored

    def rerank(
        self, candidates: list[Candidate], target_grade: float, top_k: int = TOP_K_FINAL
    ) -> list[Candidate]:
        if not candidates:
            return []
        scored = self.score_candidates(candidates, target_grade)
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [candidate for candidate, _ in scored[:top_k]]


def plain_top_k(candidates: list[Candidate], top_k: int = TOP_K_FINAL) -> list[Candidate]:
    """The retrieval_conditioning=OFF path: candidates are already sorted by
    similarity (FAISS search order), so this is just a slice -- no reranker
    involved at all."""
    return candidates[:top_k]
