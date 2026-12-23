"""Company-data scoring, called the way the .NET app calls it."""

import os
import sys
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from routers import fundamentals
from services.yahoo_fetcher import YahooFetcher

app = FastAPI()
app.include_router(fundamentals.router, prefix="/api/fundamentals")
client = TestClient(app)

# Every field of FundamentalScoreRequestDto in AllDtos.cs
HEALTHY = dict(
    ticker="GOOD", pe_ratio=14, forward_pe=12, peg_ratio=0.8, price_to_book=2, debt_to_equity=30,
    profit_margin=0.22, return_on_equity=0.24, free_cash_flow=1e9, revenue_growth=0.18, earnings_growth=0.25,
    earnings_per_share=5, current_price=100, target_mean_price=125,
)
WEAK = dict(
    ticker="WEAK", pe_ratio=60, forward_pe=55, peg_ratio=4, price_to_book=12, debt_to_equity=260,
    profit_margin=0.01, return_on_equity=0.02, free_cash_flow=-1e8, revenue_growth=-0.12, earnings_growth=-0.4,
    earnings_per_share=0.5, current_price=100, target_mean_price=95,
)


def _score_batch(*items):
    response = client.post("/api/fundamentals/score-batch", json={"items": list(items)})
    assert response.status_code == 200
    return {s["ticker"]: s for s in response.json()["scores"]}


def test_scoring_does_not_fall_back_to_neutral():
    scores = _score_batch(HEALTHY, WEAK)
    assert scores["GOOD"]["error"] is None and scores["WEAK"]["error"] is None
    assert scores["GOOD"]["composite_score"] > 70
    assert scores["WEAK"]["composite_score"] < 25


def test_ticker_without_data_is_neutral_not_an_error():
    score = _score_batch({"ticker": "BLANK"})["BLANK"]
    assert score["error"] is None
    assert score["composite_score"] == 50


@pytest.mark.parametrize("growth,expected", [(-0.10, 0), (0.30, 100)])
def test_growth_is_a_rate_not_dollars_per_share(growth, expected):
    score = _score_batch({"ticker": "X", "revenue_growth": growth, "earnings_growth": growth})["X"]
    assert score["growth_score"] == expected


def test_yahoo_growth_rates_are_fetched_separately_from_per_share_amounts():
    info = {"symbol": "X", "revenueGrowth": -0.05, "earningsGrowth": 0.1, "revenuePerShare": 25.0, "trailingEps": 6.5}
    with patch("services.yahoo_fetcher.yf.Ticker") as ticker:
        ticker.return_value.info = info
        data = YahooFetcher._fetch_single_fundamental("X")
    assert (data.revenue_growth, data.earnings_growth) == (-0.05, 0.1)
    assert (data.revenue_per_share, data.earnings_per_share) == (25.0, 6.5)


def test_half_empty_yahoo_answer_is_a_failure_so_it_is_retried():
    info = {"symbol": "X", "quoteType": "EQUITY", "trailingPE": 20.0}
    with patch("services.yahoo_fetcher.yf.Ticker") as ticker:
        ticker.return_value.info = info
        assert YahooFetcher._fetch_single_fundamental("X").error
        ticker.return_value.info = {**info, "quoteType": "ETF"}  # funds have no sector
        assert YahooFetcher._fetch_single_fundamental("X").error is None
