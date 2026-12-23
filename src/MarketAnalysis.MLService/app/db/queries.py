"""
Read-only queries against the existing Market Analysis database.
"""
import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd
from sqlalchemy import select, and_, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.db.models import (
    Stock, PriceHistory, TechnicalSignal, FundamentalSnapshot, SentimentScore,
)

logger = logging.getLogger(__name__)


async def get_active_stocks(session: AsyncSession) -> list[Stock]:
    result = await session.execute(
        select(Stock).where(Stock.IsActive == True).order_by(Stock.Ticker)
    )
    return list(result.scalars().all())


async def get_stocks_by_tickers(session: AsyncSession, tickers: list[str]) -> list[Stock]:
    result = await session.execute(
        select(Stock).where(Stock.Ticker.in_(tickers))
    )
    return list(result.scalars().all())


async def get_price_history(
    session: AsyncSession,
    stock_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    limit: int = 365,
) -> list[PriceHistory]:
    query = select(PriceHistory).where(PriceHistory.StockId == stock_id)
    if start_date:
        query = query.where(PriceHistory.Date >= start_date)
    if end_date:
        query = query.where(PriceHistory.Date <= end_date)
    query = query.order_by(PriceHistory.Date.desc()).limit(limit)
    result = await session.execute(query)
    return list(result.scalars().all())


async def get_price_history_df(
    session: AsyncSession,
    stock_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    limit: int = 365,
) -> pd.DataFrame:
    rows = await get_price_history(session, stock_id, start_date, end_date, limit)
    if not rows:
        return pd.DataFrame()
    data = [
        {
            "date": r.Date,
            "open": float(r.Open),
            "high": float(r.High),
            "low": float(r.Low),
            "close": float(r.Close),
            "adj_close": float(r.AdjClose) if r.AdjClose else float(r.Close),
            "volume": int(r.Volume),
        }
        for r in rows
    ]
    df = pd.DataFrame(data).sort_values("date").reset_index(drop=True)
    return df


async def get_stock_count(session: AsyncSession) -> int:
    result = await session.execute(
        select(func.count(Stock.Id)).where(Stock.IsActive == True)
    )
    return result.scalar_one()


async def get_price_date_range(
    session: AsyncSession,
    stock_id: int,
) -> tuple[Optional[date], Optional[date]]:
    """Get the earliest and latest price dates for a stock."""
    result = await session.execute(
        select(
            func.min(PriceHistory.Date),
            func.max(PriceHistory.Date),
        ).where(PriceHistory.StockId == stock_id)
    )
    row = result.one()
    return row[0], row[1]


# --- Batch Queries for ML Scoring ---

async def get_batch_technical_signals(
    session: AsyncSession,
    stock_ids: list[int],
    since_date: date,
) -> dict[int, list[TechnicalSignal]]:
    """Fetch technical signals for multiple stocks in one query."""
    query = select(TechnicalSignal).where(
        and_(
            TechnicalSignal.StockId.in_(stock_ids),
            TechnicalSignal.DetectedDate >= since_date,
        )
    ).order_by(TechnicalSignal.StockId, TechnicalSignal.DetectedDate.desc())
    
    result = await session.execute(query)
    rows = list(result.scalars().all())
    
    mapping: dict[int, list[TechnicalSignal]] = {sid: [] for sid in stock_ids}
    for r in rows:
        mapping[r.StockId].append(r)
    return mapping


async def get_batch_bars(
    session: AsyncSession, stock_ids: list[int], start_date: date, end_date: date,
) -> dict[int, pd.DataFrame]:
    """Daily bars per stock, oldest first."""
    result = await session.execute(
        select(PriceHistory.StockId, PriceHistory.Date, PriceHistory.Open, PriceHistory.High,
               PriceHistory.Low, PriceHistory.Close, PriceHistory.Volume)
        .where(and_(PriceHistory.StockId.in_(stock_ids),
                    PriceHistory.Date >= start_date, PriceHistory.Date <= end_date))
        .order_by(PriceHistory.StockId, PriceHistory.Date)
    )
    bars = pd.DataFrame(
        [(sid, day, float(o), float(h), float(l), float(c), int(v)) for sid, day, o, h, l, c, v in result],
        columns=["stock_id", "date", "open", "high", "low", "close", "volume"])
    return {sid: group.drop(columns="stock_id").reset_index(drop=True) for sid, group in bars.groupby("stock_id")}


async def get_sector_closes(
    session: AsyncSession, sectors: set[str], start_date: date, end_date: date,
) -> pd.DataFrame:
    """Closes of every active stock in the given sectors: ticker, sector, date, close."""
    result = await session.execute(
        select(Stock.Ticker, Stock.Sector, PriceHistory.Date, PriceHistory.Close)
        .join(PriceHistory, PriceHistory.StockId == Stock.Id)
        .where(and_(Stock.IsActive == True, Stock.Sector.in_(sectors),
                    PriceHistory.Date >= start_date, PriceHistory.Date <= end_date))
    )
    return pd.DataFrame(
        [(ticker, sector, day, float(close)) for ticker, sector, day, close in result],
        columns=["ticker", "sector", "date", "close"])


async def get_batch_fundamentals(
    session: AsyncSession, stock_ids: list[int], as_of_date: date,
) -> dict[int, list[FundamentalSnapshot]]:
    """All snapshots up to a date per stock, without the bulky raw data."""
    result = await session.execute(
        select(FundamentalSnapshot).options(defer(FundamentalSnapshot.RawData))
        .where(and_(FundamentalSnapshot.StockId.in_(stock_ids), FundamentalSnapshot.SnapshotDate <= as_of_date))
    )
    return _group_by_stock(result.scalars())


async def get_batch_sentiment(
    session: AsyncSession, stock_ids: list[int], start_date: date, end_date: date,
) -> dict[int, list[SentimentScore]]:
    """Sentiment records in a date range per stock."""
    result = await session.execute(
        select(SentimentScore).where(and_(
            SentimentScore.StockId.in_(stock_ids),
            SentimentScore.AnalysisDate >= start_date, SentimentScore.AnalysisDate <= end_date))
    )
    return _group_by_stock(result.scalars())


def _group_by_stock(rows) -> dict[int, list]:
    grouped: dict[int, list] = {}
    for row in rows:
        grouped.setdefault(row.StockId, []).append(row)
    return grouped
