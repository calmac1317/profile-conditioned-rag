"""
Readability metrics for the profile-conditioned RAG experiment.

All formulas are computed with `textstat` except jargon density (scispaCy,
optional). See personalised_rag/config.py for the constants referenced here
(TARGET_GRADE, MIN_WORDS_FOR_SCORING, HIT_TOLERANCE_GRADES).
"""

from __future__ import annotations

import re
from typing import Optional

import textstat

from personalised_rag.config import HIT_TOLERANCE_GRADES

# SMOG is deliberately not implemented: it requires ~30 sentences to be a valid
# estimate, and every output in this study is constrained to 150-200 words
# (roughly 8-15 sentences), so SMOG would be systematically unreliable here.


def normalise_for_scoring(text: str) -> str:
    """
    Restore sentence-terminating punctuation lost in MedQuAD's list
    formatting ("item - item - item" or newline-delimited "- item" bullets,
    with no periods), which otherwise collapses an entire bulleted passage
    into a single mega-sentence for textstat's sentence_count(). A 234-word,
    1-sentence list scores FKGL 82 -- not because the content is hard, but
    because the words/sentence term in the FKGL formula has no sentence
    boundaries to divide by. Diagnosed 2026-07-12: 10/278 study-corpus
    chunks were inflated by exactly this artifact (one to FKGL 82.4).

    FOR SCORING ONLY. Never mutates the passage used for embedding,
    generation, or RAGAS faithfulness -- an LLM-generated bulleted answer
    hits the identical artifact, so this must be applied at BOTH corpus
    index time (personalised_rag/reranker.py's fkgl metadata) AND output
    scoring time (evaluate.py), on a throwaway copy, with the original text
    stored/passed through unchanged everywhere else.
    """
    normalised = text

    # Newline-delimited bullets ("\n  - item") -> sentence break before the item.
    normalised = re.sub(r"\n\s*-\s*", ". ", normalised)

    # Inline dash-delimited bullets ("item - item - item" on one line) ->
    # sentence break. Matches a dash with whitespace on both sides, which is
    # how MedQuAD's flattened list items are joined; deliberately does NOT
    # match hyphenated compound words (no surrounding spaces) or a dash used
    # mid-word, so ordinary hyphenation is left alone.
    normalised = re.sub(r"\s-\s", ". ", normalised)

    # Clean up whitespace/punctuation left behind by the substitutions above.
    normalised = re.sub(r"\s+", " ", normalised).strip()
    normalised = re.sub(r"\.\s*\.", ".", normalised)  # doubled periods
    normalised = re.sub(r"\s+([.!?])", r"\1", normalised)  # space before punctuation

    # Ensure the passage ends with terminal punctuation, so a trailing list
    # item (or any answer with no final period) isn't left as an
    # undelimited final "sentence".
    if normalised and normalised[-1] not in ".!?":
        normalised += "."

    return normalised


def word_count(text: str) -> int:
    return len(text.split())


def meets_min_words(text: str, min_words: int) -> bool:
    return word_count(text) >= min_words


def fkgl(text: str) -> float:
    """Flesch-Kincaid Grade Level."""
    return float(textstat.flesch_kincaid_grade(text))


def flesch_reading_ease(text: str) -> float:
    return float(textstat.flesch_reading_ease(text))


def dale_chall(text: str) -> float:
    """Dale-Chall readability score — vocabulary-sensitive (familiar-word list),
    so it partially covers the same ground as jargon density when scispaCy is
    unavailable."""
    return float(textstat.dale_chall_readability_score(text))


def gunning_fog(text: str) -> float:
    return float(textstat.gunning_fog(text))


def readability_fit(output_fkgl: float, target_grade: float) -> float:
    """
    |FKGL(output) - target_grade(persona)|, lower is better.

    Deliberately a *fit-to-target* metric, not "lower FKGL is better": a system
    that simplifies every output regardless of persona would be rewarded by a
    raw-simplicity metric even on high-literacy personas, which would let the
    prompt-only baseline win trivially by always writing simply. Fit-to-target
    only rewards genuine profile conditioning — it penalises a high-literacy
    persona being handed a grade-6 answer just as much as a low-literacy
    persona being handed a grade-12 one. Do not change this to abs(fkgl) or
    min(fkgl).
    """
    return abs(output_fkgl - target_grade)


def signed_deviation(output_fkgl: float, target_grade: float) -> float:
    """FKGL - target. Positive = output too hard for the persona; negative =
    too easy. Direction is lost in readability_fit's absolute value, so this
    is kept alongside it to diagnose *which way* a system misses."""
    return output_fkgl - target_grade


def hit(output_fkgl: float, target_grade: float, tolerance: float = HIT_TOLERANCE_GRADES) -> bool:
    """Binary: within `tolerance` grades of the target. An interpretable
    secondary figure alongside the continuous readability_fit."""
    return readability_fit(output_fkgl, target_grade) <= tolerance


# ── Optional secondary metric: jargon density via scispaCy ──────────────────
# Time-boxed to one load attempt per process. If scispaCy / en_core_sci_sm
# isn't installed cleanly (it's heavy and fiddly on Intel Mac), this degrades
# to None and the pipeline continues — Dale-Chall is the fallback proxy for
# vocabulary burden. Do not retry the import on every call.
_scispacy_nlp = "not_attempted"  # sentinel; becomes a spaCy pipeline or None


def _load_scispacy():
    global _scispacy_nlp
    if _scispacy_nlp != "not_attempted":
        return _scispacy_nlp
    try:
        import spacy

        _scispacy_nlp = spacy.load("en_core_sci_sm")
    except Exception:
        _scispacy_nlp = None
    return _scispacy_nlp


def jargon_density(text: str) -> Optional[float]:
    """Biomedical entities per 100 words, via scispaCy's en_core_sci_sm.
    Returns None if scispaCy is unavailable — callers must treat None as
    "not computed", not as zero jargon."""
    nlp = _load_scispacy()
    if nlp is None:
        return None
    doc = nlp(text)
    n_words = word_count(text)
    if n_words == 0:
        return None
    return 100.0 * len(doc.ents) / n_words
