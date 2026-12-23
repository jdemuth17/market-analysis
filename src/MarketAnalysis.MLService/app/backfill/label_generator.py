"""
Label generation and training dataset export.

Reads PriceHistory from the database, computes forward returns at multiple
horizons, generates binary labels per category, builds the full feature matrix
using vectorized computations, and exports to parquet for fast training.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select

from app.config import settings
from app.db.connection import async_session
from app.db.models import Stock, PriceHistory, TechnicalSignal, FundamentalSnapshot, SentimentScore
from app.db.queries import get_active_stocks
from app.features.feature_sets import ALL_FEATURES
from app.features.stock_features import WARMUP_BARS, build_feature_frame, sector_momentum

logger = logging.getLogger(__name__)

# Label thresholds
LABEL_CONFIG = {
    "daytrade": {"horizon": 1, "threshold": 0.02},       # 1 day, >2%
    "swingtrade": {"horizon": 5, "threshold": 0.05},      # 5 days, >5%
    "shorttermhold": {"horizon": 10, "threshold": 0.08},   # 10 days, >8%
    "longtermhold": {"horizon": 30, "threshold": 0.15},    # 30 days, >15%
}

EXPORT_DIR = Path("training_data")


def _compute_forward_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute forward returns at 1, 5, 10, 30 day horizons.
    Input: DataFrame with columns [date, close] sorted by date ascending.
    Output: DataFrame with return_Xd and label_category columns.
    """
    df = prices_df.copy()
    close = df["close"]

    for horizon in [1, 5, 10, 30]:
        df[f"return_{horizon}d"] = close.shift(-horizon) / close - 1

    # Generate binary labels
    for category, cfg in LABEL_CONFIG.items():
        horizon = cfg["horizon"]
        threshold = cfg["threshold"]
        df[f"label_{category}"] = (df[f"return_{horizon}d"] > threshold).astype(float)
        # Set NaN for rows where we can't compute forward returns
        df.loc[df[f"return_{horizon}d"].isna(), f"label_{category}"] = np.nan

    return df


async def _precompute_sector_momentum(session, stocks: list) -> dict[str, pd.DataFrame]:
    """Sector momentum over the full price history: {ticker: DataFrame indexed by date}."""
    by_id = {s.Id: s for s in stocks if s.Sector}
    result = await session.execute(
        select(PriceHistory.StockId, PriceHistory.Date, PriceHistory.Close)
        .where(PriceHistory.StockId.in_(list(by_id)))
    )
    closes = pd.DataFrame(
        [(by_id[sid].Ticker, by_id[sid].Sector, day, float(close)) for sid, day, close in result],
        columns=["ticker", "sector", "date", "close"])
    logger.info(f"Loaded {len(closes)} price rows for sector momentum")
    return sector_momentum(closes)


async def _build_dataset_for_stock(
    stock_id: int,
    ticker: str,
    sentiment_records: list,
    momentum: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Build complete feature + label DataFrame for one stock."""
    async with async_session() as session:
        # Get prices
        result = await session.execute(
            select(PriceHistory)
            .where(PriceHistory.StockId == stock_id)
            .order_by(PriceHistory.Date)
        )
        prices = result.scalars().all()

    if len(prices) < 250:  # Need at least ~1 year for SMA200
        return None

    # Build price DataFrame
    pdf = pd.DataFrame([{
        "date": p.Date,
        "open": float(p.Open),
        "high": float(p.High),
        "low": float(p.Low),
        "close": float(p.Close),
        "adj_close": float(p.AdjClose) if p.AdjClose else float(p.Close),
        "volume": int(p.Volume),
    } for p in prices]).sort_values("date").reset_index(drop=True)

    async with async_session() as session:
        signals = (await session.execute(
            select(TechnicalSignal).where(TechnicalSignal.StockId == stock_id)
        )).scalars().all()
        fundamentals = (await session.execute(
            select(FundamentalSnapshot).where(FundamentalSnapshot.StockId == stock_id)
        )).scalars().all()

    # Same function as live scoring, then forward returns and labels
    df = _compute_forward_returns(build_feature_frame(pdf, signals, fundamentals, sentiment_records, momentum))

    # Add metadata
    df["stock_id"] = stock_id
    df["ticker"] = ticker

    # Keep only rows where SMA200 is valid (need 200+ days warm-up)
    df = df.iloc[WARMUP_BARS:].reset_index(drop=True)

    # Select final columns
    label_cols = [
        "return_1d", "return_5d", "return_10d", "return_30d",
        "label_daytrade", "label_swingtrade", "label_shorttermhold", "label_longtermhold",
    ]
    meta_cols = ["stock_id", "ticker", "date"]
    output_cols = meta_cols + ALL_FEATURES + label_cols
    df = df[[c for c in output_cols if c in df.columns]]

    return df


async def run_label_generation():
    """
    Build the full training dataset for all active stocks.
    Exports to parquet files in training_data/ directory.
    """
    logger.info("Label generation and training dataset export starting")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    async with async_session() as session:
        stocks = await get_active_stocks(session)

        # Batch-load all sentiment records for all active stocks in one query
        stock_ids = [s.Id for s in stocks]
        logger.info(f"Batch-loading sentiment records for {len(stock_ids)} stocks")
        sent_result = await session.execute(
            select(SentimentScore)
            .where(SentimentScore.StockId.in_(stock_ids))
            .order_by(SentimentScore.StockId, SentimentScore.AnalysisDate)
        )
        all_sentiment_records = sent_result.scalars().all()
        sentiment_map: dict[int, list] = {sid: [] for sid in stock_ids}
        for rec in all_sentiment_records:
            sentiment_map[rec.StockId].append(rec)
        logger.info(f"Loaded {len(all_sentiment_records)} sentiment records")

        # Precompute sector momentum for all stocks before per-stock loop
        sector_momentum_map = await _precompute_sector_momentum(session, stocks)

    logger.info(f"Building training data for {len(stocks)} stocks")

    all_frames = []
    processed = 0
    skipped = 0

    for idx, stock in enumerate(stocks):
        try:
            df = await _build_dataset_for_stock(
                stock.Id,
                stock.Ticker,
                sentiment_map[stock.Id],
                sector_momentum_map.get(stock.Ticker),
            )
            if df is not None and len(df) > 0:
                all_frames.append(df)
                processed += 1
            else:
                skipped += 1
        except Exception as e:
            logger.error(f"Failed to build dataset for {stock.Ticker}: {e}")
            skipped += 1

        if (idx + 1) % 100 == 0:
            logger.info(f"Progress: {idx + 1}/{len(stocks)} stocks processed")

    if not all_frames:
        raise RuntimeError("No training data generated. Check that price backfill ran first.")

    # Combine all stocks
    full_dataset = pd.concat(all_frames, ignore_index=True)

    # Sort by date for proper time-ordered splits
    full_dataset = full_dataset.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Export
    parquet_path = EXPORT_DIR / "training_dataset.parquet"
    full_dataset.to_parquet(parquet_path, index=False)

    # Also export summary stats
    stats = {
        "total_rows": len(full_dataset),
        "total_stocks": processed,
        "skipped_stocks": skipped,
        "date_range": f"{full_dataset['date'].min()} to {full_dataset['date'].max()}",
        "features": len(ALL_FEATURES),
        "label_positive_rates": {},
    }
    for cat in LABEL_CONFIG:
        col = f"label_{cat}"
        if col in full_dataset.columns:
            valid = full_dataset[col].dropna()
            stats["label_positive_rates"][cat] = f"{valid.mean():.3f} ({int(valid.sum())}/{len(valid)})"

    logger.info(f"Training dataset exported to {parquet_path}")
    logger.info(f"Stats: {stats}")

    # Save stats
    import json
    stats_path = EXPORT_DIR / "dataset_stats.json"
    # Convert date objects for JSON
    stats["date_range"] = str(stats["date_range"])
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    logger.info(
        f"Label generation complete: {len(full_dataset)} rows, "
        f"{processed} stocks, exported to {parquet_path}"
    )
