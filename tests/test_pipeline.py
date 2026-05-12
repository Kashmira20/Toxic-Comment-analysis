# tests/test_pipeline.py
# Unit tests for preprocessing, impact scoring, and model logic.
# Run with: pytest tests/ -v --cov=src

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.preprocessor import clean_text, batch_clean
from src.pipeline.impact_scorer import (
    calculate_impact_score,
    classify_impact,
    get_suggestion,
    score_comment,
)

# Preprocessing Tests


class TestPreprocessor:

    def test_lowercasing(self):
        result = clean_text("HELLO WORLD")
        assert result == "hello world"

    def test_removes_urls(self):
        result = clean_text("visit https://example.com for more")
        assert "http" not in result
        assert "example" not in result

    def test_removes_html_tags(self):
        result = clean_text("<b>bold text</b>")
        assert "<b>" not in result
        assert "bold text" in result

    def test_removes_punctuation(self):
        result = clean_text("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_handles_empty_string(self):
        result = clean_text("")
        assert result == ""

    def test_handles_non_string_input(self):
        result = clean_text(None)
        assert result == ""

    def test_handles_numeric_input(self):
        result = clean_text(12345)
        assert result == ""

    def test_collapses_whitespace(self):
        result = clean_text("hello    world")
        assert "  " not in result

    def test_batch_clean_returns_list(self):
        texts = ["Hello World", "Another text", None]
        results = batch_clean(texts)
        assert isinstance(results, list)
        assert len(results) == 3

    def test_stopword_removal(self):
        result = clean_text("this is a test of stopword removal", remove_stopwords=True)
        # "this", "is", "a", "of" are stopwords and should be removed
        assert "this" not in result.split()
        assert "is" not in result.split()

    def test_negation_preserved_with_stopword_removal(self):
        result = clean_text("this is not bad at all", remove_stopwords=True)
        # "not" must be preserved despite being a stopword
        assert "not" in result


# Impact Scoring Tests


class TestImpactScorer:

    def test_score_formula(self):
        # Verify weighted formula: 0.6 * 0.8 + 0.4 * 0.6 = 0.48 + 0.24 = 0.72
        score = calculate_impact_score(0.8, 0.6)
        assert abs(score - 0.72) < 0.001

    def test_score_clipped_to_one(self):
        score = calculate_impact_score(1.0, 1.0)
        assert score == 1.0

    def test_score_zero(self):
        score = calculate_impact_score(0.0, 0.0)
        assert score == 0.0

    def test_classify_high(self):
        assert classify_impact(0.75) == "High"
        assert classify_impact(0.65) == "High"

    def test_classify_medium(self):
        assert classify_impact(0.64) == "Medium"
        assert classify_impact(0.35) == "Medium"

    def test_classify_low(self):
        assert classify_impact(0.34) == "Low"
        assert classify_impact(0.0) == "Low"

    def test_suggestion_high(self):
        suggestion = get_suggestion("High")
        assert "block" in suggestion.lower() or "do not engage" in suggestion.lower()

    def test_suggestion_medium(self):
        suggestion = get_suggestion("Medium")
        assert "cautious" in suggestion.lower() or "ignore" in suggestion.lower()

    def test_suggestion_low(self):
        suggestion = get_suggestion("Low")
        assert "safe" in suggestion.lower() or "no action" in suggestion.lower()

    def test_suggestion_unknown_category(self):
        result = get_suggestion("Unknown")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_score_comment_returns_impact_result(self):
        result = score_comment(
            toxicity_score=0.8,
            negative_emotion_score=0.7,
            top_emotion="anger",
            all_emotions={"anger": 0.7, "joy": 0.1},
        )
        assert result.category in ["Low", "Medium", "High"]
        assert 0 <= result.impact_score <= 1
        assert isinstance(result.suggestion, str)
        assert result.top_emotion == "anger"


# Edge Case Tests


class TestEdgeCases:

    def test_clean_text_only_spaces(self):
        result = clean_text("     ")
        assert result.strip() == ""

    def test_clean_text_special_chars_only(self):
        result = clean_text("!@#$%^&*()")
        assert result.strip() == ""

    def test_clean_text_unicode(self):
        result = clean_text("Caf\u00e9 is \u00e9pur\u00e9e")
        assert isinstance(result, str)

    def test_impact_score_boundary_at_65(self):
        # Exactly at the High threshold
        score = calculate_impact_score(1.0, 0.125)
        # 0.6*1.0 + 0.4*0.125 = 0.6 + 0.05 = 0.65
        assert classify_impact(score) == "High"

    def test_impact_score_boundary_at_35(self):
        score = 0.35
        assert classify_impact(score) == "Medium"

    def test_batch_clean_empty_list(self):
        result = batch_clean([])
        assert result == []
