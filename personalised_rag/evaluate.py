"""
Per-output evaluation: RAGAS faithfulness (H2) + all readability metrics (H1,
M1/M2). One call per generated item; the batch-run scripts (03_run_full.py)
own retry/backoff and resumability, not this module.
"""

from __future__ import annotations

import os
from typing import Optional

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from personalised_rag.config import GENERATE_MODEL, MIN_WORDS_FOR_SCORING
from personalised_rag import readability as rd
from personalised_rag.retry import with_retry

_faithfulness_metric: Optional[Faithfulness] = None


def _get_faithfulness_metric() -> Faithfulness:
    """Lazily built singleton: ragas 0.4's Faithfulness needs an
    InstructorBaseRagasLLM wrapper (ragas.llms.llm_factory), constructed once
    and reused rather than rebuilt per item."""
    global _faithfulness_metric
    if _faithfulness_metric is None:
        # AsyncOpenAI, not OpenAI: ragas 0.4's collections API (.score())
        # runs the metric via asyncio.run(...) internally and requires an
        # async-capable client -- a sync client raises TypeError deep inside
        # ragas.llms.base.agenerate().
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        # ragas's own default (max_tokens=1024) truncated the internal
        # statement-generation call's structured output on longer answers +
        # 5-document contexts, raising IncompleteOutputException on every
        # retry (deterministic, not transient -- backoff alone can't fix
        # it). ragas.llms.base's own docstring recommends 4096+ for this.
        llm = llm_factory(GENERATE_MODEL, client=client, max_tokens=4096)
        _faithfulness_metric = Faithfulness(llm=llm)
    return _faithfulness_metric


def compute_faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    """RAGAS faithfulness of `answer` against the retrieved `contexts`
    (0.0-1.0, higher = more faithful)."""
    metric = _get_faithfulness_metric()
    result = with_retry(
        lambda: metric.score(user_input=question, response=answer, retrieved_contexts=contexts),
        label="ragas_faithfulness",
    )
    return float(result.value)


def compute_readability_metrics(answer: str, target_grade: float) -> dict:
    """All M2 (personalisation) readability metrics for one generated
    answer. Returns None for the FKGL-derived fields (not zero) when the
    validity gate excludes the output -- a None is auditable as "not
    computed", a 0 would silently look like a real score."""
    wc = rd.word_count(answer)  # on the ORIGINAL answer -- word count is unaffected by scoring normalisation
    if wc < MIN_WORDS_FOR_SCORING:
        return {
            "word_count": wc,
            "fkgl": None,
            "readability_fit": None,
            "signed_deviation": None,
            "hit": None,
            "flesch_reading_ease": None,
            "dale_chall": None,
            "gunning_fog": None,
            "jargon_density": rd.jargon_density(answer),
        }

    # A bulleted/list-formatted LLM answer hits the identical sentence-
    # boundary artifact as the corpus chunks (see normalise_for_scoring's
    # docstring) -- this is the H1 primary outcome, so it gets the same fix
    # as the corpus, on a scoring-only copy. `answer` itself is untouched
    # and is what gets logged to results.csv.
    scoring_text = rd.normalise_for_scoring(answer)
    output_fkgl = rd.fkgl(scoring_text)
    return {
        "word_count": wc,
        "fkgl": output_fkgl,
        "readability_fit": rd.readability_fit(output_fkgl, target_grade),
        "signed_deviation": rd.signed_deviation(output_fkgl, target_grade),
        "hit": rd.hit(output_fkgl, target_grade),
        "flesch_reading_ease": rd.flesch_reading_ease(scoring_text),
        "dale_chall": rd.dale_chall(scoring_text),
        "gunning_fog": rd.gunning_fog(scoring_text),
        "jargon_density": rd.jargon_density(answer),
    }


def evaluate_item(question: str, answer: str, contexts: list[str], target_grade: float) -> dict:
    """Full evaluation for one generated item: readability metrics + RAGAS
    faithfulness, merged into a single dict ready for a results.csv row."""
    metrics = compute_readability_metrics(answer, target_grade)
    metrics["faithfulness"] = compute_faithfulness(question, answer, contexts)
    return metrics
