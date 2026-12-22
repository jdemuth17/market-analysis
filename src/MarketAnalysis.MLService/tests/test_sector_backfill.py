"""A rebuilt database must get sectors, or the sector features would train on zeros."""
import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.backfill import price_backfill, sector_backfill
from app.config import settings
from app.routers.backfill import BackfillRequest


class FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def commit(self):
        pass


@pytest.fixture
def run(monkeypatch):
    def _run(stocks, yahoo):
        looked_up, saved = [], {}

        async def active(session):
            return [SimpleNamespace(Ticker=t, Sector=s) for t, s in stocks.items()]

        async def save(session, ticker, **details):
            saved[ticker] = details["sector"]

        def fetch(ticker):
            looked_up.append(ticker)
            return {"name": ticker, "sector": yahoo[ticker], "industry": None, "exchange": None} if ticker in yahoo else None

        monkeypatch.setattr(sector_backfill, "async_session", FakeSession)
        monkeypatch.setattr(sector_backfill, "get_active_stocks", active)
        monkeypatch.setattr(sector_backfill, "get_or_create_stock", save)
        monkeypatch.setattr(sector_backfill, "_fetch_sector", fetch)
        asyncio.run(sector_backfill.run_sector_backfill())
        return sorted(looked_up), saved

    return _run


def test_only_missing_sectors_are_looked_up(run):
    looked_up, saved = run({"A": "Energy", "B": None, "C": None}, {"B": "Technology", "C": "Healthcare"})
    assert looked_up == ["B", "C"]
    assert saved == {"B": "Technology", "C": "Healthcare"}


def test_a_few_stocks_without_a_sector_are_fine(run):
    run({"A": None, "B": None, "SPY": None}, {"A": "Energy", "B": "Energy"})


def test_mostly_blank_sectors_stop_the_rebuild(run):
    with pytest.raises(RuntimeError, match="Only 1 of 4"):
        run({"A": None, "B": None, "C": None, "D": None}, {"A": "Energy"})


def test_default_backfill_fills_sectors_after_prices():
    phases = BackfillRequest().phases
    assert phases.index("prices") < phases.index("sectors") < phases.index("labels")


def test_history_is_limited_to_the_scanned_indexes():
    assert settings.backfill_indexes == ["sp500", "nasdaq100"]
