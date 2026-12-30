"""
Loads what live scoring needs from the database and builds model inputs with the same code as
training (app/features/stock_features.py).
"""
import logging
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import queries
from app.features.feature_sets import FUNDAMENTAL_FEATURES, SENTIMENT_FEATURES
from app.features.stock_features import (
    PATTERN_MAX_AGE_DAYS, SENTIMENT_MAX_AGE_DAYS, WARMUP_BARS, build_feature_frame, sector_momentum,
)

logger = logging.getLogger(__name__)

# A stock whose last price is older than this is not scored
MAX_PRICE_AGE_DAYS = 7


class FeatureBuilder:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def build_recent_features(
        self, stocks: list, as_of: date, model_columns: list[str],
    ) -> dict[int, pd.DataFrame]:
        """
        Feature rows for each stock's latest bars: the last row is today's input for XGBoost, the
        rows before it are the LSTM's sequence. Stocks without enough or recent prices are left out.
        """
        if not stocks:
            return {}
        ids = [s.Id for s in stocks]
        rows_needed = settings.lstm_sequence_length + 1
        # Trading days to calendar days, with room for holidays
        start = as_of - timedelta(days=int((WARMUP_BARS + rows_needed) * 1.5) + 30)

        prices = await queries.get_batch_bars(self.session, ids, start, as_of)
        signals = await queries.get_batch_technical_signals(
            self.session, ids, since_date=start - timedelta(days=PATTERN_MAX_AGE_DAYS))
        # Only load what the models use
        uses = set(model_columns)
        fundamentals = (await queries.get_batch_fundamentals(self.session, ids, as_of)
                        if uses & set(FUNDAMENTAL_FEATURES) else {})
        sentiments = (await queries.get_batch_sentiment(
            self.session, ids, start - timedelta(days=SENTIMENT_MAX_AGE_DAYS), as_of)
            if uses & set(SENTIMENT_FEATURES) else {})
        # Peers are all active stocks of the sector, as in training, not just the requested ones
        sectors = {s.Sector for s in stocks if s.Sector}
        momentum = sector_momentum(await queries.get_sector_closes(self.session, sectors, start, as_of))

        result = {}
        for stock in stocks:
            bars = prices.get(stock.Id)
            if bars is None or len(bars) <= WARMUP_BARS:
                logger.info(f"{stock.Ticker}: not enough price history to score")
                continue
            last_bar = bars["date"].iloc[-1]
            if (as_of - last_bar).days > MAX_PRICE_AGE_DAYS:
                logger.info(f"{stock.Ticker}: last price is from {last_bar}, not scored")
                continue
            frame = build_feature_frame(
                bars,
                self._dated_by_last_bar(signals.get(stock.Id, []), last_bar),
                fundamentals.get(stock.Id, []),
                sentiments.get(stock.Id, []),
                momentum.get(stock.Ticker),
            )
            result[stock.Id] = frame.iloc[WARMUP_BARS:].tail(rows_needed).reset_index(drop=True)
        return result

    @staticmethod
    def _dated_by_last_bar(signals: list, last_bar: date) -> list:
        """
        The scan stamps patterns with the day it ran, which can be after the last bar (weekends,
        before the close). They describe the prices up to the last bar, so date them there; training
        dates them that way too.
        """
        latest = max((s.DetectedDate for s in signals), default=last_bar)
        if latest <= last_bar:
            return signals
        # Of several runs after the last bar, only the newest replaces that day's analysis
        kept = [s for s in signals if s.DetectedDate < last_bar]
        return kept + [
            SimpleNamespace(DetectedDate=last_bar, PatternType=s.PatternType,
                            Direction=s.Direction, Confidence=s.Confidence, Status=s.Status)
            for s in signals if s.DetectedDate == latest
        ]
