"""
Sector backfill: look up the sector of every active stock that has none yet.

The sector momentum features group stocks by sector. Price history alone doesn't carry it, so
without this step a rebuilt database would train on zeros and then see real values live.
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import yfinance as yf

from app.db.connection import async_session
from app.db.queries import get_active_stocks
from app.db.writes import get_or_create_stock

logger = logging.getLogger(__name__)

BATCH_SIZE = 50
MAX_WORKERS = 5
MIN_COVERAGE = 0.5  # below this, sector features would be mostly blank


def _fetch_sector(ticker: str) -> dict | None:
    """Sector details from Yahoo, or None if unavailable. Uses Yahoo's names, as the daily scan does."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as e:
        logger.warning(f"Sector lookup failed for {ticker}: {e}")
        return None
    if not info.get("sector"):
        return None
    return {
        "name": info.get("longName") or info.get("shortName"),
        "sector": info["sector"],
        "industry": info.get("industry"),
        "exchange": info.get("exchange"),
    }


async def run_sector_backfill():
    """Fill in missing sectors. Saves after each batch, so a re-run only looks up what is left."""
    async with async_session() as session:
        stocks = await get_active_stocks(session)
    if not stocks:
        raise RuntimeError("No active stocks found. Run price backfill first.")

    missing = [s.Ticker for s in stocks if not s.Sector]
    logger.info(f"Looking up sectors for {len(missing)} of {len(stocks)} stocks")

    found = 0
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for i in range(0, len(missing), BATCH_SIZE):
            batch = missing[i:i + BATCH_SIZE]
            results = await asyncio.gather(*(loop.run_in_executor(pool, _fetch_sector, t) for t in batch))
            async with async_session() as session:
                for ticker, details in zip(batch, results):
                    if details:
                        await get_or_create_stock(session, ticker, **details)
                        found += 1
                await session.commit()

    covered = len(stocks) - len(missing) + found
    logger.info(f"Sector backfill complete: {covered} of {len(stocks)} stocks have a sector")
    if covered < MIN_COVERAGE * len(stocks):
        raise RuntimeError(
            f"Only {covered} of {len(stocks)} stocks have a sector, so training would be unreliable. "
            "Yahoo is probably limiting requests; try again later, finished lookups are kept."
        )
