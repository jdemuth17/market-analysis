"""Reasons for the daily email: only real headlines, and 'none found' when the AI has nothing."""

import json
import os
import sys
from datetime import date
from unittest.mock import patch
from urllib.parse import unquote_plus

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
from models.sentiment import SentimentSource, SentimentText
from routers.ai_analysis import get_ollama_client
from services.news_scraper import recent_company_query

DAY, BEFORE = date(2026, 12, 29), date(2026, 12, 28)


def _news(title, day=DAY, url="https://news.example/1"):
    return SentimentText(source=SentimentSource.NEWS, text=title, url=url, published_date=day)


NEWS = [_news("Old story", date(2026, 12, 20)), _news("ACME profit beats forecasts", BEFORE, "https://news.example/beat"),
        _news("ACME shares jump", DAY, "javascript:alert(1)"), _news("Undated", None),
        _news("ACME Dec 2026 131.000 call Stock Price, News, Quote & History - Yahoo")]


def _ask(answer, news=NEWS):
    prompts = []

    class Ollama:
        async def chat(self, model, messages, format_schema=None):
            prompts.append(messages[-1]["content"])
            if isinstance(answer, Exception):
                raise answer
            return {"message": {"content": answer if isinstance(answer, str) else json.dumps(answer)}}

    app.dependency_overrides[get_ollama_client] = lambda: Ollama()
    try:
        with patch("routers.ai_analysis.news_scraper") as scraper:
            scraper.fetch_news.return_value = news
            response = TestClient(app).post("/api/ai-analysis/move-reasons", json={"items": [
                {"ticker": "ACME", "name": "Acme Inc", "change_pct": 4.2, "market_change_pct": 0.1,
                 "day": str(DAY), "previous_day": str(BEFORE)}]})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    return response.json()[0], prompts


def test_the_link_comes_from_the_feed_not_from_the_ai():
    result, [prompt] = _ask({"headline_number": 2, "reason": "Profit beat forecasts."})
    assert result["reason"] == "Profit beat forecasts."
    assert result["headline"]["url"] == "https://news.example/beat"
    assert "Old story" not in prompt and "Undated" not in prompt and "131.000" not in prompt
    assert prompt.index("ACME shares jump") < prompt.index("ACME profit beats")


@pytest.mark.parametrize("answer", [
    {"headline_number": None, "reason": ""},
    {"headline_number": 0, "reason": "Made up"},
    {"headline_number": 9, "reason": "Made up"},
    {"headline_number": 1, "reason": ""},
    {"headline_number": 1, "reason": "See https://evil.example"},
])
def test_no_usable_answer_means_no_reason(answer):
    result, _ = _ask(answer)
    assert (result["ai_answered"], result["reason"], result["headline"]) == (True, None, None)


@pytest.mark.parametrize("answer", [RuntimeError("down"), "not json"])
def test_headlines_are_still_returned_when_the_ai_is_down(answer):
    result, _ = _ask(answer)
    assert not result["ai_answered"]
    assert [h["title"] for h in result["headlines"]] == ["ACME shares jump", "ACME profit beats forecasts"]
    assert result["headlines"][0]["url"] is None


def test_the_ai_is_not_asked_without_headlines():
    result, prompts = _ask({"headline_number": 1, "reason": "x"}, news=[])
    assert prompts == [] and result["headlines"] == []


@pytest.mark.parametrize("company, ticker, searched", [
    ("Ford Motor Company", "F", '"Ford Motor"'), ("Akamai Technologies, Inc.", "AKAM", '("Akamai Technologies" OR AKAM)'),
    ("CoStar Group, Inc.", "CSGP", '("CoStar Group" OR CSGP)'), ("Amazon.com, Inc.", "AMZN", '("Amazon" OR AMZN)'),
    ("Deere & Company", "DE", '"Deere"'), ("Visa Inc.", "V", '"Visa"'), ("Alphabet Inc. Class A", "GOOGL", '("Alphabet" OR GOOGL)'),
])
def test_companies_are_searched_by_the_name_headlines_use(company, ticker, searched):
    assert unquote_plus(recent_company_query(company, ticker)) == f"{searched} stock when:3d"
