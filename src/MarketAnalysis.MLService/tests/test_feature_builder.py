"""
Property-based and unit tests for the sentiment feature helper.

Covers:
  - sentiment_from_records: value ranges, source routing, empty fallback
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import date, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from app.features.feature_sets import SENTIMENT_FEATURES
from app.features.stock_features import sentiment_from_records


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sentiment_record(source: str, pos: float, neg: float, neutral: float, sample: int = 10):
    """Build a mock SentimentScore ORM object."""
    rec = MagicMock()
    rec.Source = source
    rec.PositiveScore = pos
    rec.NegativeScore = neg
    rec.NeutralScore = neutral
    rec.SampleSize = sample
    return rec


# ---------------------------------------------------------------------------
# sentiment_from_records
# ---------------------------------------------------------------------------

class TestComputeSentimentFromRecords:

    def test_empty_records_returns_neutral_defaults(self):
        result = sentiment_from_records([])
        assert result["news_positive"] == 0.5
        assert result["reddit_neutral"] == 0.5
        assert result["stocktwits_negative"] == 0.5
        assert result["sentiment_sample_size"] == 0.0

    def test_news_source_populates_news_columns(self):
        rec = _make_sentiment_record("news", pos=0.8, neg=0.1, neutral=0.1, sample=100)
        result = sentiment_from_records([rec])
        assert result["news_positive"] == pytest.approx(0.8)
        assert result["news_negative"] == pytest.approx(0.1)
        assert result["news_neutral"] == pytest.approx(0.1)
        assert result["sentiment_sample_size"] == pytest.approx(100.0)
        # Other sources stay at defaults
        assert result["reddit_positive"] == 0.5
        assert result["stocktwits_positive"] == 0.5

    def test_reddit_source_populates_reddit_columns(self):
        rec = _make_sentiment_record("reddit", pos=0.3, neg=0.6, neutral=0.1, sample=50)
        result = sentiment_from_records([rec])
        assert result["reddit_positive"] == pytest.approx(0.3)
        assert result["reddit_negative"] == pytest.approx(0.6)
        assert result["news_positive"] == 0.5  # unchanged

    def test_stocktwits_source_populates_stocktwits_columns(self):
        rec = _make_sentiment_record("stocktwits", pos=0.7, neg=0.2, neutral=0.1, sample=200)
        result = sentiment_from_records([rec])
        assert result["stocktwits_positive"] == pytest.approx(0.7)
        assert result["sentiment_sample_size"] == pytest.approx(200.0)

    def test_multiple_sources_cumulates_sample_size(self):
        recs = [
            _make_sentiment_record("news", 0.6, 0.2, 0.2, sample=100),
            _make_sentiment_record("reddit", 0.4, 0.4, 0.2, sample=50),
            _make_sentiment_record("stocktwits", 0.5, 0.3, 0.2, sample=75),
        ]
        result = sentiment_from_records(recs)
        assert result["sentiment_sample_size"] == pytest.approx(225.0)
        assert result["news_positive"] == pytest.approx(0.6)
        assert result["reddit_positive"] == pytest.approx(0.4)
        assert result["stocktwits_positive"] == pytest.approx(0.5)

    def test_unknown_source_is_ignored(self):
        rec = _make_sentiment_record("bloomberg", pos=0.9, neg=0.05, neutral=0.05, sample=500)
        result = sentiment_from_records([rec])
        # All sources stay at defaults; sample_size unchanged
        assert result["news_positive"] == 0.5
        assert result["sentiment_sample_size"] == 0.0

    @given(
        pos=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        neg=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        neutral=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        sample=st.integers(min_value=0, max_value=10_000),
    )
    @settings(max_examples=50)
    def test_output_keys_always_present(self, pos, neg, neutral, sample):
        rec = _make_sentiment_record("news", pos, neg, neutral, sample)
        result = sentiment_from_records([rec])
        expected_keys = {
            "news_positive", "news_negative", "news_neutral",
            "reddit_positive", "reddit_negative", "reddit_neutral",
            "stocktwits_positive", "stocktwits_negative", "stocktwits_neutral",
            "sentiment_sample_size",
        }
        assert expected_keys == set(result.keys())

    def test_case_insensitive_source_matching(self):
        recs = [
            _make_sentiment_record("NEWS", pos=0.7, neg=0.2, neutral=0.1, sample=10),
            _make_sentiment_record("Reddit", pos=0.6, neg=0.1, neutral=0.3, sample=20),
        ]
        result = sentiment_from_records(recs)
        assert result["news_positive"] == pytest.approx(0.7)
        assert result["reddit_positive"] == pytest.approx(0.6)
