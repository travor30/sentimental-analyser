"""
Tests for sentiment_analyser.py
Run with: python -m pytest tests.py -v
"""

import pytest
from sentiment_analyser import analyse, tokenise, analyse_multiple


class TestTokenise:
    def test_lowercases_text(self):
        assert tokenise("Hello World") == ["hello", "world"]

    def test_removes_punctuation(self):
        assert tokenise("great!") == ["great"]

    def test_empty_string(self):
        assert tokenise("") == []

    def test_numbers_excluded(self):
        tokens = tokenise("I have 3 cats")
        assert "3" not in tokens


class TestAnalyse:
    def test_positive_text_returns_positive_label(self):
        result = analyse("This is absolutely brilliant and wonderful!")
        assert result["label"] == "Positive"
        assert result["score"] > 0

    def test_negative_text_returns_negative_label(self):
        result = analyse("This is terrible and awful. I hate it.")
        assert result["label"] == "Negative"
        assert result["score"] < 0

    def test_neutral_text(self):
        result = analyse("The cat sat on the mat.")
        assert result["label"] == "Neutral"

    def test_score_in_valid_range(self):
        result = analyse("I love love love this amazing wonderful brilliant product!")
        assert -1.0 <= result["score"] <= 1.0

    def test_positive_words_extracted(self):
        result = analyse("I love this great product")
        assert "love" in result["positive_words"] or "great" in result["positive_words"]

    def test_negative_words_extracted(self):
        result = analyse("This is terrible and awful")
        assert "terrible" in result["negative_words"] or "awful" in result["negative_words"]

    def test_word_count_correct(self):
        result = analyse("Hello world this is five")
        assert result["word_count"] == 5

    def test_empty_string_returns_neutral(self):
        result = analyse("")
        assert result["label"] == "Neutral"

    def test_returns_all_required_keys(self):
        result = analyse("Some text here")
        required_keys = {"score", "label", "confidence", "raw_score", "word_count",
                         "positive_words", "negative_words", "breakdown"}
        assert required_keys.issubset(result.keys())

    def test_confidence_in_valid_range(self):
        result = analyse("Great day!")
        assert 0 <= result["confidence"] <= 100


class TestAnalyseMultiple:
    def test_returns_correct_count(self):
        texts = ["Great!", "Terrible!", "Okay."]
        results = analyse_multiple(texts)
        assert len(results) == 3

    def test_each_result_has_text_field(self):
        texts = ["Great!", "Bad!"]
        results = analyse_multiple(texts)
        for r in results:
            assert "text" in r

    def test_long_text_truncated_in_preview(self):
        long_text = "great " * 30
        results = analyse_multiple([long_text])
        assert len(results[0]["text"]) <= 83  # 80 chars + "..."
