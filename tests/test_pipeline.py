# tests/test_pipeline.py
# Unit tests for preprocessing, impact scoring, and model logic.
# Run with: pytest tests/ -v

import sys
from pathlib import Path

import pytest  # noqa: F401 — used via pytest decorators and skip

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.preprocessor import (
    clean_text,
    batch_clean,
    _NLTK_AVAILABLE,
)  # noqa: E402
from src.pipeline.impact_scorer import (  # noqa: E402
    calculate_impact_score,
    classify_impact,
    get_suggestion,
    score_comment,
)


class TestPreprocessor:

    def test_lowercasing(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_removes_urls(self):
        result = clean_text("visit https://example.com for more info")
        assert "http" not in result

    def test_removes_html_tags(self):
        result = clean_text("<b>bold text</b>")
        assert "<b>" not in result
        assert "bold text" in result

    def test_removes_punctuation(self):
        result = clean_text("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result

    def test_handles_empty_string(self):
        assert clean_text("") == ""

    def test_handles_non_string_input(self):
        assert clean_text(None) == ""

    def test_handles_numeric_input(self):
        assert clean_text(12345) == ""

    def test_collapses_whitespace(self):
        assert clean_text("hello    world") == "hello world"

    def test_batch_clean_returns_list(self):
        assert isinstance(batch_clean(["Hello", "World"]), list)

    def test_batch_clean_length(self):
        assert len(batch_clean(["a", "b", "c"])) == 3

    def test_batch_clean_with_none(self):
        result = batch_clean(["hello", None, "world"])
        assert len(result) == 3
        assert result[1] == ""

    def test_batch_clean_empty_list(self):
        assert batch_clean([]) == []

    def test_stopword_removal_runs_without_error(self):
        result = clean_text("this is a simple test", remove_stopwords=True)
        assert isinstance(result, str)

    def test_stopword_removal_with_nltk(self):
        if not _NLTK_AVAILABLE:
            pytest.skip("nltk not installed")
        result = clean_text("this is a test of stopword removal", remove_stopwords=True)
        assert "this" not in result.split()

    def test_negation_preserved_with_nltk(self):
        if not _NLTK_AVAILABLE:
            pytest.skip("nltk not installed")
        result = clean_text("this is not bad at all", remove_stopwords=True)
        assert "not" in result

    def test_url_with_path_removed(self):
        result = clean_text("go to www.site.com/page/123 now")
        assert "www" not in result

    def test_unicode_characters_preserved(self):
        result = clean_text("Café is nice")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_only_spaces_returns_empty(self):
        assert clean_text("     ").strip() == ""

    def test_only_punctuation_returns_empty(self):
        assert clean_text("!@#$%^&*()").strip() == ""


class TestImpactScorer:

    def test_formula_basic(self):
        assert abs(calculate_impact_score(0.8, 0.6) - 0.72) < 0.001

    def test_formula_second(self):
        assert abs(calculate_impact_score(1.0, 0.5) - 0.80) < 0.001

    def test_score_clipped_to_one(self):
        assert calculate_impact_score(1.0, 1.0) == 1.0

    def test_score_zero(self):
        assert calculate_impact_score(0.0, 0.0) == 0.0

    def test_score_is_float(self):
        assert isinstance(calculate_impact_score(0.5, 0.5), float)

    def test_classify_high_above_threshold(self):
        assert classify_impact(0.75) == "High"

    def test_classify_high_at_boundary(self):
        assert classify_impact(0.65) == "High"

    def test_classify_medium_just_below_high(self):
        assert classify_impact(0.64) == "Medium"

    def test_classify_medium_at_lower_boundary(self):
        assert classify_impact(0.35) == "Medium"

    def test_classify_low_just_below_medium(self):
        assert classify_impact(0.34) == "Low"

    def test_classify_low_at_zero(self):
        assert classify_impact(0.0) == "Low"

    def test_suggestion_high_mentions_block(self):
        s = get_suggestion("High").lower()
        assert "block" in s or "do not engage" in s

    def test_suggestion_medium_mentions_cautious(self):
        s = get_suggestion("Medium").lower()
        assert "cautious" in s or "ignore" in s

    def test_suggestion_low_is_safe(self):
        s = get_suggestion("Low").lower()
        assert "safe" in s or "no action" in s

    def test_suggestion_unknown_returns_string(self):
        result = get_suggestion("Unknown")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_score_comment_returns_correct_type(self):
        from src.pipeline.impact_scorer import ImpactResult

        result = score_comment(0.8, 0.7, "anger", {"anger": 0.7})
        assert isinstance(result, ImpactResult)

    def test_score_comment_category_valid(self):
        result = score_comment(0.8, 0.7, "anger", {})
        assert result.category in ["Low", "Medium", "High"]

    def test_score_comment_impact_in_range(self):
        result = score_comment(0.5, 0.5, "neutral", {})
        assert 0 <= result.impact_score <= 1

    def test_score_comment_has_suggestion(self):
        result = score_comment(0.5, 0.5, "neutral", {})
        assert len(result.suggestion) > 0

    def test_score_comment_preserves_top_emotion(self):
        result = score_comment(0.3, 0.2, "joy", {})
        assert result.top_emotion == "joy"

    def test_score_comment_preserves_all_emotions(self):
        emotions = {"anger": 0.7, "joy": 0.1}
        result = score_comment(0.8, 0.7, "anger", emotions)
        assert result.all_emotions == emotions


class TestEdgeCases:

    def test_impact_score_exact_high_boundary(self):
        score = calculate_impact_score(1.0, 0.125)
        assert abs(score - 0.65) < 0.001
        assert classify_impact(score) == "High"

    def test_impact_score_exact_medium_boundary(self):
        assert classify_impact(0.35) == "Medium"

    def test_clean_text_newlines(self):
        assert "\n" not in clean_text("line one\nline two")

    def test_clean_text_tabs(self):
        assert "\t" not in clean_text("word1\tword2")

    def test_batch_all_none(self):
        assert batch_clean([None, None, None]) == ["", "", ""]

    def test_batch_all_empty(self):
        assert batch_clean(["", "", ""]) == ["", "", ""]

    def test_clean_text_long_string(self):
        result = clean_text("hello world " * 500)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_classify_boundary_values(self):
        assert classify_impact(1.0) == "High"
        assert classify_impact(0.0) == "Low"

    def test_score_comment_zero_scores(self):
        result = score_comment(0.0, 0.0, "neutral", {})
        assert result.category == "Low"
        assert result.impact_score == 0.0

    def test_score_comment_max_scores(self):
        result = score_comment(1.0, 1.0, "anger", {})
        assert result.category == "High"
        assert result.impact_score == 1.0
