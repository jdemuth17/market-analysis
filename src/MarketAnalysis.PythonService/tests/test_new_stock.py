"""Stocks with a short price history, as every stock has right after a database rebuild."""

import os
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.technicals import PatternType
from routers import technicals
from services.stocktwits_scraper import StockTwitsScraper
from utils.rate_limiter import TokenBucketRateLimiter

app = FastAPI()
app.include_router(technicals.router, prefix="/api/technicals")
client = TestClient(app)


def test_short_history_skips_the_long_average_but_keeps_the_rest():
    rng = np.random.default_rng(1)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 126)))
    bars = [
        {"date": str(d.date()), "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1_000_000}
        for d, c in zip(pd.bdate_range("2026-01-01", periods=126), close)
    ]
    response = client.post("/api/technicals/full-analysis", json={
        "ticker": "NEW", "bars": bars, "indicators": ["rsi_14", "sma_200", "obv"],
        "patterns": [p.value for p in PatternType],
    })
    assert response.status_code == 200
    data = response.json()
    assert [i["name"] for i in data["indicators"]] == ["RSI_14", "OBV"]
    assert data["detected_patterns"]


def test_stocktwits_is_skipped_not_waited_for_when_the_hourly_allowance_is_spent():
    empty = TokenBucketRateLimiter(max_tokens=0, refill_rate=0.05)
    with patch("services.stocktwits_scraper.stocktwits_rate_limiter", empty), \
            patch("services.stocktwits_scraper.requests.get") as get:
        started = time.monotonic()
        assert StockTwitsScraper().fetch_messages("ABC") == []
        assert time.monotonic() - started < 1
        get.assert_not_called()
