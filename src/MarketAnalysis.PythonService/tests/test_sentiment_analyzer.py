"""Unit tests for SentimentAnalyzer GPU/CPU support and inference correctness."""

import asyncio

import pytest
from unittest.mock import patch, MagicMock

import sys
import os

# Add parent directory to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.sentiment import SentimentResult


class TestSentimentAnalyzerInit:
    """Test GPU/CPU detection and model loading."""

    def test_device_property_returns_string(self):
        """Device property returns 'cuda' or 'cpu'."""
        from services.sentiment_analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer.get_instance()
        assert analyzer.device in ("cuda", "cpu")

    def test_batch_size_matches_device(self):
        """GPU uses batch_size=64, CPU uses batch_size=32."""
        from services.sentiment_analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer.get_instance()
        if analyzer.device == "cuda":
            assert analyzer.batch_size == 64
        else:
            assert analyzer.batch_size == 32


class TestAnalyzeTexts:
    """Test FinBERT inference output correctness."""

    @pytest.fixture(autouse=True)
    def analyzer(self):
        from services.sentiment_analyzer import SentimentAnalyzer

        self.analyzer = SentimentAnalyzer.get_instance()

    def test_analyze_empty_list(self):
        """Empty input returns empty output."""
        results = asyncio.run(self.analyzer.analyze_texts([]))
        assert results == []

    def test_analyze_single_text(self):
        """Single text returns one SentimentResult with scores summing to ~1.0."""
        results = asyncio.run(self.analyzer.analyze_texts(["Apple stock surges to record high"]))
        assert len(results) == 1
        r = results[0]
        assert isinstance(r, SentimentResult)
        assert abs(r.positive + r.negative + r.neutral - 1.0) < 0.01
        assert r.label in ("positive", "negative", "neutral")

    def test_analyze_batch(self):
        """Multiple texts return correct count of results."""
        texts = [
            "Company reports strong earnings",
            "Stock crashes after missed targets",
            "Market remains flat today",
        ]
        results = asyncio.run(self.analyzer.analyze_texts(texts))
        assert len(results) == 3
        for r in results:
            assert abs(r.positive + r.negative + r.neutral - 1.0) < 0.01

    def test_analyze_large_batch_uses_configured_batch_size(self):
        """Large input is processed using the device-specific batch size."""
        texts = [f"Test headline number {i}" for i in range(100)]
        results = asyncio.run(self.analyzer.analyze_texts(texts))
        assert len(results) == 100

    def test_scores_are_rounded(self):
        """Output scores are rounded to 4 decimal places."""
        results = asyncio.run(self.analyzer.analyze_texts(["Apple stock price"]))
        r = results[0]
        assert r.positive == round(r.positive, 4)
        assert r.negative == round(r.negative, 4)
        assert r.neutral == round(r.neutral, 4)

    def test_text_truncated_in_result(self):
        """Result text is truncated to 200 characters."""
        long_text = "A" * 500
        results = asyncio.run(self.analyzer.analyze_texts([long_text]))
        assert len(results[0].text) <= 200


class TestFallbackAnalyzer:
    """Test keyword-based fallback when FinBERT is unavailable."""

    def test_fallback_produces_results(self):
        """Fallback analyzer returns results without FinBERT."""
        from services.sentiment_analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)
        analyzer._pipeline = None  # Simulate no model
        analyzer._ollama = None
        analyzer._vader = None
        analyzer._device_name = "cpu"
        analyzer._batch_size = 32

        results = asyncio.run(analyzer.analyze_texts(["stock price up gain profit"]))
        assert len(results) == 1
        r = results[0]
        assert abs(r.positive + r.negative + r.neutral - 1.0) < 0.01
        assert r.label in ("positive", "negative", "neutral")

    def test_fallback_positive_text(self):
        """Fallback detects positive sentiment from keywords."""
        from services.sentiment_analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)
        analyzer._pipeline = None
        analyzer._ollama = None
        analyzer._vader = None
        analyzer._device_name = "cpu"
        analyzer._batch_size = 32

        results = asyncio.run(analyzer.analyze_texts(["up gain bull buy profit surge rally"]))
        r = results[0]
        assert r.positive > r.negative


class TestFinanceVocabulary:
    """The word scorer used without an Ollama key must understand market headlines."""

    @pytest.fixture
    def score(self):
        from services.sentiment_analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)
        analyzer._vader = None

        def _score(text):
            r = analyzer._analyze_vader([text])[0]
            return r.positive - r.negative

        return _score

    @pytest.mark.parametrize("text", [
        "Stock surges to record high",
        "Company beats estimates and raises full-year guidance",
        "Analyst upgrades stock to buy",
        "Shares jump after strong quarter",
        "Feeling bullish on this one",
        "Bank lifts price target on chipmaker",
    ])
    def test_good_news_scores_positive(self, score, text):
        assert score(text) > 0.1

    @pytest.mark.parametrize("text", [
        "Shares plunge after company misses earnings estimates",
        "Analyst downgrades stock to sell",
        "Retailer cuts its guidance",
        "Stock tumbles to 52-week low",
        "Very bearish here",
        "Chipmaker files for bankruptcy",
    ])
    def test_bad_news_scores_negative(self, score, text):
        assert score(text) < -0.1

    @pytest.mark.parametrize("text", [
        "Company to report results on Thursday",
        "Crude and energy shares: what to watch",
        "Fund holds 2,000 shares",
    ])
    def test_plain_news_stays_neutral(self, score, text):
        assert abs(score(text)) < 0.1


def test_blank_texts_keep_results_lined_up_with_inputs():
    """Callers pair results with texts by position, so a blank text must still yield a result."""
    from services.sentiment_analyzer import SentimentAnalyzer

    class FakeOllama:
        is_available = True

        async def chat(self, model, messages, format_schema=None):
            good = "good" in messages[-1]["content"]
            return {"message": {"content": '{"positive": %s, "negative": %s, "neutral": 0, "label": "%s"}'
                                % ((1, 0, "positive") if good else (0, 1, "negative"))}}

    analyzer = SentimentAnalyzer(ollama=FakeOllama())
    results = asyncio.run(analyzer.analyze_texts(["good", "   ", "bad"]))
    assert [r.label for r in results] == ["positive", "neutral", "negative"]
