"""AI analyst reports: what the model is told, and which of its answers are accepted."""

import json
import os
import sys
from datetime import date, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
from models.sentiment import SentimentSource, SentimentText
from routers.ai_analysis import get_ollama_client


def _answer(direction="bullish", stop=95, entry=100, target=110, **changes):
    return {
        "summary": "s", "direction": direction, "outlook": "o", "key_factors": ["k"], "risk_factors": ["r"],
        "recommendation": "Hold", "confidence": 0.7,
        "trade_levels": {"entry": entry, "stop_loss": stop, "profit_target": target, "exit_price": target, "rationale": "r"},
    } | changes


class FakeOllama:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    async def chat(self, model, messages, format_schema=None):
        self.prompts.append(messages[-1]["content"])
        return {"message": {"content": json.dumps(self.answers.pop(0))}}


def _item(ticker="AAPL", prices=()):
    return {"ticker": ticker, "price_history": list(prices), "technicals": {}, "fundamentals": {}, "sentiment": {}}


def _headline(text, day):
    return SentimentText(source=SentimentSource.NEWS, text=text, published_date=day)


@pytest.fixture
def news():
    with patch("routers.ai_analysis.news_scraper") as scraper:
        scraper.fetch_news.return_value = []
        yield scraper.fetch_news


def _batch(ollama, *items):
    app.dependency_overrides[get_ollama_client] = lambda: ollama
    try:
        response = TestClient(app).post("/api/ai-analysis/batch-reports", json={"items": list(items)})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("answer, accepted", [
    (_answer("bullish", stop=95, target=110), True),
    (_answer("bearish", stop=105, target=90), True),
    (_answer("neutral", stop=95, target=110), True),
    (_answer("neutral", stop=105, target=90), True),
    (_answer("bullish", stop=105, target=90), False),
    (_answer("bearish", stop=95, target=110), False),
    (_answer("neutral", stop=105, target=110), False),
    (_answer("sideways"), False),
    (_answer(recommendation="Buy, but only on a pullback"), False),
])
def test_levels_must_fit_the_direction(news, answer, accepted):
    [result] = _batch(FakeOllama(answer), _item())
    assert result["success"] is accepted
    assert ("data" in result) is accepted


def test_model_sees_the_latest_30_days_whatever_order_they_arrive_in(news):
    start = date(2026, 1, 1)
    bars = [{"date": (start + timedelta(days=i)).isoformat(), "open": 1, "high": 1, "low": 1, "close": 100 + i, "volume": 1}
            for i in range(35)]
    ollama = FakeOllama(_answer())
    _batch(ollama, _item(prices=reversed(bars)))  # the web app sends newest first

    prompt = ollama.prompts[0]
    assert "Current: $134.00" in prompt
    assert bars[4]["date"] not in prompt
    assert all(bar["date"] in prompt for bar in bars[5:])


def test_each_model_call_gets_its_own_headlines_newest_first(news):
    news.side_effect = lambda ticker, max_items: [
        _headline(f"{ticker} old story", date(2026, 1, 1)), _headline(f"{ticker} cuts forecast", date(2026, 1, 9))]
    ollama = FakeOllama(_answer(), _answer())
    _batch(ollama, _item("AAA"), _item("BBB"))

    first, second = ollama.prompts
    assert first.index("2026-01-09: AAA cuts forecast") < first.index("2026-01-01: AAA old story")
    assert "BBB" not in first
    assert "BBB cuts forecast" in second


def test_a_news_outage_does_not_stop_the_report(news):
    news.side_effect = RuntimeError("offline")
    ollama = FakeOllama(_answer())
    [result] = _batch(ollama, _item())
    assert result["success"]
    assert "No headlines available" in ollama.prompts[0]
