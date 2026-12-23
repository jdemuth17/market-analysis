"""
Mock integration tests for label_generator sentiment backfill.

Tests verify correct population of sentiment columns when the DB returns known data, using in-memory mocks (no DB required).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import date, timedelta
from unittest.mock import MagicMock, AsyncMock, patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.features.stock_features import sentiment_from_records


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sentiment_record(source: str, pos: float, neg: float, neutral: float,
                            analysis_date: date = date(2024, 6, 1), sample: int = 10):
    rec = MagicMock()
    rec.Source = source
    rec.PositiveScore = pos
    rec.NegativeScore = neg
    rec.NeutralScore = neutral
    rec.SampleSize = sample
    rec.AnalysisDate = analysis_date
    return rec


# ---------------------------------------------------------------------------
# Sentiment backfill logic tests
# ---------------------------------------------------------------------------

class TestSentimentBackfill:
    """
    Validate that sentiment_from_records integrates correctly with
    the date-based lookup logic expected in label_generator backfill.
    """

    def test_no_records_all_neutral(self):
        result = sentiment_from_records([])
        assert result["news_positive"] == 0.5
        assert result["reddit_positive"] == 0.5
        assert result["stocktwits_positive"] == 0.5
        assert result["sentiment_sample_size"] == 0.0

    def test_single_news_record_populates_news_columns_only(self):
        rec = _make_sentiment_record("news", pos=0.75, neg=0.15, neutral=0.10, sample=50)
        result = sentiment_from_records([rec])
        assert result["news_positive"] == pytest.approx(0.75)
        assert result["news_negative"] == pytest.approx(0.15)
        assert result["reddit_positive"] == 0.5   # unchanged
        assert result["stocktwits_positive"] == 0.5  # unchanged
        assert result["sentiment_sample_size"] == pytest.approx(50.0)

    def test_three_sources_all_populated(self):
        recs = [
            _make_sentiment_record("news", 0.6, 0.2, 0.2, sample=100),
            _make_sentiment_record("reddit", 0.4, 0.4, 0.2, sample=80),
            _make_sentiment_record("stocktwits", 0.55, 0.3, 0.15, sample=60),
        ]
        result = sentiment_from_records(recs)
        assert result["news_positive"] == pytest.approx(0.6)
        assert result["reddit_positive"] == pytest.approx(0.4)
        assert result["stocktwits_positive"] == pytest.approx(0.55)
        assert result["sentiment_sample_size"] == pytest.approx(240.0)

    @given(
        sources=st.lists(
            st.sampled_from(["news", "reddit", "stocktwits"]),
            min_size=1, max_size=3, unique=True,
        ),
        pos=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=40)
    def test_sentiment_values_always_in_range(self, sources, pos):
        """Property: all output score values stay in [0, 1]."""
        recs = [_make_sentiment_record(s, pos, 1 - pos, 0.0, sample=1) for s in sources]
        result = sentiment_from_records(recs)
        score_keys = [k for k in result if k != "sentiment_sample_size"]
        for key in score_keys:
            assert 0.0 <= result[key] <= 1.0, f"{key}={result[key]} out of range"
