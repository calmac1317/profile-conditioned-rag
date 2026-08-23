"""
Tests for personalised_rag/readability.py.

Priority (per the build order): verify readability_fit's maths on known
values before anything downstream depends on it, since a sign or abs() bug
here would silently invalidate H1.
"""

import textstat

from personalised_rag import readability as r

SIMPLE_TEXT = "The cat sat on the mat. It was a sunny day. The dog ran fast."
COMPLEX_TEXT = (
    "The pathophysiological manifestations of hypothyroidism necessitate "
    "comprehensive endocrinological evaluation, incorporating thyrotropin "
    "concentration measurement alongside peripheral thyroid hormone "
    "quantification to substantiate the diagnostic hypothesis."
)


class TestFitMaths:
    """Pure arithmetic — no textstat dependency, hand-computable."""

    def test_readability_fit_is_absolute_difference(self):
        assert r.readability_fit(10.0, 6.0) == 4.0
        assert r.readability_fit(2.0, 6.0) == 4.0  # symmetric: too easy costs the same as too hard

    def test_readability_fit_zero_when_exact(self):
        assert r.readability_fit(6.0, 6.0) == 0.0

    def test_readability_fit_is_not_raw_simplicity(self):
        # A high-literacy persona (target=12) handed a very simple output (fkgl=3)
        # must score WORSE than one handed an on-target output (fkgl=12), even
        # though the simple output has a lower raw FKGL. This is the property
        # that distinguishes fit-to-target from "lower FKGL is better".
        simple_output_fkgl = 3.0
        on_target_output_fkgl = 12.0
        target = 12.0
        assert r.readability_fit(simple_output_fkgl, target) > r.readability_fit(
            on_target_output_fkgl, target
        )

    def test_signed_deviation_direction(self):
        assert r.signed_deviation(10.0, 6.0) == 4.0   # too hard -> positive
        assert r.signed_deviation(2.0, 6.0) == -4.0    # too easy -> negative

    def test_hit_within_tolerance(self):
        assert r.hit(6.5, 6.0, tolerance=1.0) is True
        assert r.hit(7.0, 6.0, tolerance=1.0) is True
        assert r.hit(7.1, 6.0, tolerance=1.0) is False

    def test_hit_default_tolerance_matches_config(self):
        from personalised_rag.config import HIT_TOLERANCE_GRADES

        assert r.hit(6.0 + HIT_TOLERANCE_GRADES, 6.0) is True
        assert r.hit(6.0 + HIT_TOLERANCE_GRADES + 0.01, 6.0) is False


class TestFormulaWrappers:
    """Our wrappers must agree with the underlying textstat call, and a
    jargon-dense complex passage must score as harder than a simple one."""

    def test_fkgl_matches_textstat(self):
        assert r.fkgl(SIMPLE_TEXT) == textstat.flesch_kincaid_grade(SIMPLE_TEXT)

    def test_dale_chall_matches_textstat(self):
        assert r.dale_chall(SIMPLE_TEXT) == textstat.dale_chall_readability_score(SIMPLE_TEXT)

    def test_gunning_fog_matches_textstat(self):
        assert r.gunning_fog(SIMPLE_TEXT) == textstat.gunning_fog(SIMPLE_TEXT)

    def test_flesch_reading_ease_matches_textstat(self):
        assert r.flesch_reading_ease(SIMPLE_TEXT) == textstat.flesch_reading_ease(SIMPLE_TEXT)

    def test_simple_text_scores_easier_than_complex_text(self):
        assert r.fkgl(SIMPLE_TEXT) < r.fkgl(COMPLEX_TEXT)
        assert r.dale_chall(SIMPLE_TEXT) < r.dale_chall(COMPLEX_TEXT)
        assert r.flesch_reading_ease(SIMPLE_TEXT) > r.flesch_reading_ease(COMPLEX_TEXT)


class TestWordCountGate:
    def test_word_count(self):
        assert r.word_count("one two three") == 3

    def test_meets_min_words(self):
        assert r.meets_min_words("a " * 100, 100) is True
        assert r.meets_min_words("a " * 99, 100) is False


class TestNormaliseForScoring:
    """Diagnosed 2026-07-12: MedQuAD list-formatted text ('item - item -
    item' or newline '- item' bullets, no periods) collapses to 1 sentence
    under textstat.sentence_count(), inflating FKGL. normalise_for_scoring
    restores sentence breaks at those list boundaries for scoring only."""

    # Real worst-case chunk from the study corpus: chunk_id 47-1
    # (focus="Prevent diabetes problems: Keep your mouth healthy"),
    # FKGL 82.4 on the raw text before this fix.
    DENTAL_LIST_CHUNK = (
        "often or all of the time - dry, rough tongue - pain in the mouth - cracked lips "
        "- mouth sores or infection - problems chewing, eating, swallowing, or talking "
        "- taking medicine to keep your mouth wet that your doctor or dentist prescribes "
        "- rinsing with afluoride mouth rinse to prevent cavities - using sugarless gum or "
        "mints to increase saliva flow - taking frequent sips of water - avoiding tobacco, "
        "caffeine, and alcoholic beverages - using ahumidifier"
    )

    SYNTHETIC_BULLETED_ANSWER = (
        "To manage your condition, follow these steps - take your medicine every day "
        "- eat less salt and sugar - check your weight each morning - call your doctor "
        "if you feel worse - rest when you are tired"
    )

    def test_dental_list_chunk_sentence_count_increases(self):
        raw_sentences = textstat.sentence_count(self.DENTAL_LIST_CHUNK)
        normalised = r.normalise_for_scoring(self.DENTAL_LIST_CHUNK)
        normalised_sentences = textstat.sentence_count(normalised)
        assert raw_sentences == 1  # confirms the artifact is present before the fix
        assert normalised_sentences > 5

    def test_dental_list_chunk_fkgl_drops_substantially(self):
        # This fixture is a shortened excerpt of the real chunk_id=47-1,
        # whose FULL text scores FKGL 82.4 raw; this excerpt still shows
        # the same inflation (>25) and the same order-of-magnitude drop.
        raw_fkgl = r.fkgl(self.DENTAL_LIST_CHUNK)
        normalised_fkgl = r.fkgl(r.normalise_for_scoring(self.DENTAL_LIST_CHUNK))
        assert raw_fkgl > 25  # the inflated artifact value
        assert normalised_fkgl < 15  # a plausible grade level for this content

    def test_synthetic_bulleted_answer_sentence_count_increases(self):
        raw_sentences = textstat.sentence_count(self.SYNTHETIC_BULLETED_ANSWER)
        normalised = r.normalise_for_scoring(self.SYNTHETIC_BULLETED_ANSWER)
        normalised_sentences = textstat.sentence_count(normalised)
        assert raw_sentences == 1
        assert normalised_sentences >= 5  # 5 bulleted clauses in the fixture

    def test_synthetic_bulleted_answer_fkgl_drops(self):
        raw_fkgl = r.fkgl(self.SYNTHETIC_BULLETED_ANSWER)
        normalised_fkgl = r.fkgl(r.normalise_for_scoring(self.SYNTHETIC_BULLETED_ANSWER))
        assert normalised_fkgl < raw_fkgl

    def test_normalised_text_ends_with_terminal_punctuation(self):
        result = r.normalise_for_scoring("no ending punctuation at all")
        assert result[-1] in ".!?"

    def test_already_well_punctuated_text_is_left_functionally_equivalent(self):
        # Ordinary prose (already has real sentence breaks) shouldn't be
        # meaningfully altered by this normalisation.
        prose = "The cat sat on the mat. It was a sunny day. The dog ran fast."
        normalised = r.normalise_for_scoring(prose)
        assert textstat.sentence_count(normalised) == textstat.sentence_count(prose)

    def test_hyphenated_compound_words_are_not_split(self):
        # No surrounding spaces around the hyphen -> must NOT be treated as
        # a list delimiter.
        text = "This is a well-known, evidence-based treatment for type 2 diabetes."
        normalised = r.normalise_for_scoring(text)
        assert "well-known" in normalised
        assert "evidence-based" in normalised

    def test_does_not_mutate_input(self):
        original = self.DENTAL_LIST_CHUNK
        original_copy = str(original)
        r.normalise_for_scoring(original)
        assert original == original_copy


class TestJargonDensityDegradesGracefully:
    def test_returns_none_or_float(self):
        # Whether or not scispaCy is installed in this environment, the
        # function must not raise, and must return None or a non-negative float.
        result = r.jargon_density(COMPLEX_TEXT)
        assert result is None or result >= 0.0
