"""
Live scoring must give the models the same inputs they were trained on: for the same stock and day,
FeatureBuilder (which loads a limited window) has to match the row training builds from full history.
"""
import asyncio
import os
import sys
from datetime import date, timedelta
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from app.config import settings
from app.db import queries
from app.features.feature_builder import FeatureBuilder
from app.features.feature_sets import ALL_FEATURES, SECTOR_FEATURES, model_feature_columns
from app.features.sequence_builder import build_training_sequences, live_sequence
from app.features.stock_features import WARMUP_BARS, build_feature_frame, sector_momentum
from app.models.model_registry import model_registry
from app.routers import predict as predict_router

AS_OF = date(2026, 12, 18)  # a Friday


def _bars(rng, n, end=AS_OF):
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    spread = close * np.abs(rng.normal(0, 0.015, n))
    return pd.DataFrame({
        "date": [d.date() for d in pd.bdate_range(end=end, periods=n)],
        "open": close, "high": close + spread, "low": close - spread, "close": close,
        "volume": rng.integers(1_000_000, 3_000_000, n),
    })


def _signal(day, kind, direction, confidence, status="forming"):
    return NS(DetectedDate=day, PatternType=kind, Direction=direction, Confidence=confidence, Status=status)


class Market:
    """In-memory stand-in for the database queries FeatureBuilder uses."""

    def __init__(self, monkeypatch, n_stocks=8, n_bars=700):
        rng = np.random.default_rng(7)
        self.stocks = [NS(Id=i, Ticker=f"T{i}", Sector="Tech" if i < 6 else "Energy") for i in range(n_stocks)]
        self.bars = {s.Id: _bars(rng, n_bars) for s in self.stocks}
        self.signals = {s.Id: [
            _signal(self.bars[s.Id]["date"].iloc[k], kind, direction, float(rng.integers(40, 95)))
            for k in range(119, n_bars, 30)
            for kind, direction in (("BullFlag", "Bullish"), ("DoubleTop", "Bearish"))
        ] for s in self.stocks}
        self.sentiments = {s.Id: [
            NS(AnalysisDate=AS_OF - timedelta(days=20), Source="News", PositiveScore=0.7, NegativeScore=0.1,
               NeutralScore=0.2, SampleSize=12)] for s in self.stocks}
        fields = ["PeRatio", "ForwardPe", "PegRatio", "PriceToBook", "ProfitMargin", "OperatingMargin", "ReturnOnEquity",
                  "DebtToEquity", "FreeCashFlow", "RevenuePerShare", "EarningsPerShare", "Beta", "DividendYield",
                  "ValueScore", "QualityScore", "GrowthScore", "SafetyScore", "MarketCap"]
        self.fundamentals = {s.Id: [
            NS(SnapshotDate=AS_OF - timedelta(days=age), **{f: float(rng.uniform(1, 90)) for f in fields})
            for age in (200, 30)] for s in self.stocks}

        async def bars(_, ids, start, end):
            return {i: b[(b["date"] >= start) & (b["date"] <= end)].reset_index(drop=True)
                    for i, b in self.bars.items() if i in ids}

        async def closes(_, sectors, start, end):
            c = self.closes()
            return c[c["sector"].isin(sectors) & (c["date"] >= start) & (c["date"] <= end)]

        async def signals(_, ids, since_date):
            return {i: [s for s in self.signals[i] if s.DetectedDate >= since_date] for i in ids}

        async def fundamentals(_, ids, as_of):
            return {i: self.fundamentals[i] for i in ids}

        async def sentiment(_, ids, start, end):
            return {i: self.sentiments[i] for i in ids}

        async def by_ticker(_, tickers):
            return [s for s in self.stocks if s.Ticker in tickers]

        monkeypatch.setattr(queries, "get_batch_bars", bars)
        monkeypatch.setattr(queries, "get_sector_closes", closes)
        monkeypatch.setattr(queries, "get_batch_technical_signals", signals)
        monkeypatch.setattr(queries, "get_batch_fundamentals", fundamentals)
        monkeypatch.setattr(queries, "get_batch_sentiment", sentiment)
        monkeypatch.setattr(predict_router, "get_stocks_by_tickers", by_ticker)

    def closes(self):
        return pd.concat([self.bars[s.Id][["date", "close"]].assign(ticker=s.Ticker, sector=s.Sector)
                          for s in self.stocks], ignore_index=True)

    def training_rows(self, stock):
        frame = build_feature_frame(
            self.bars[stock.Id], self.signals[stock.Id], self.fundamentals[stock.Id],
            self.sentiments[stock.Id], sector_momentum(self.closes()).get(stock.Ticker))
        return frame.iloc[WARMUP_BARS:].reset_index(drop=True)

    def live_rows(self, stocks, as_of=AS_OF):
        return asyncio.run(FeatureBuilder(None).build_recent_features(stocks, as_of, ALL_FEATURES))


@pytest.fixture
def market(monkeypatch):
    return Market(monkeypatch)


def test_live_rows_equal_training_rows(market):
    live = market.live_rows(market.stocks)
    rows = settings.lstm_sequence_length + 1
    for stock in market.stocks:
        assert live[stock.Id]["date"].iloc[-1] == AS_OF
        pd.testing.assert_frame_equal(
            live[stock.Id][ALL_FEATURES], market.training_rows(stock)[ALL_FEATURES].tail(rows).reset_index(drop=True),
            rtol=1e-5, atol=1e-6)
    today = pd.concat([f.tail(1) for f in live.values()])
    # The comparison means nothing if the inputs were all defaults
    assert (today[["best_pattern_confidence", "news_positive", "pe_ratio", "rsi_14"]] != 0).all().all()
    assert (live[0][SECTOR_FEATURES].iloc[-1] != 0).all()


def test_scores_do_not_depend_on_the_other_stocks_requested(market):
    together = market.live_rows(market.stocks)
    alone = market.live_rows([market.stocks[0]])
    pd.testing.assert_frame_equal(alone[0][ALL_FEATURES], together[0][ALL_FEATURES])


def test_live_lstm_sequence_equals_training_sequence(market):
    stock = market.stocks[0]
    cols = model_feature_columns()
    dataset = market.training_rows(stock).assign(ticker=stock.Ticker, label=1.0)
    X, _, _, keys = build_training_sequences(dataset, cols, "label", return_keys=True)
    assert pd.Timestamp(keys["date"].iloc[-1]) == pd.Timestamp(AS_OF)
    np.testing.assert_allclose(live_sequence(market.live_rows([stock])[0], cols), X[-1], atol=1e-3)


def test_new_stock_with_one_year_of_prices_gets_an_lstm_sequence(market):
    market.bars[0] = market.bars[0].tail(251).reset_index(drop=True)
    assert live_sequence(market.live_rows([market.stocks[0]])[0], model_feature_columns()) is not None


def test_too_short_or_stale_history_is_not_scored(market):
    market.bars[0] = market.bars[0].tail(200).reset_index(drop=True)
    market.bars[1] = market.bars[1].iloc[:-10]
    assert set(market.live_rows(market.stocks[:3])) == {2}


def test_weekend_scan_patterns_describe_the_last_bar(market):
    sunday = AS_OF + timedelta(days=2)
    market.signals[0] += [
        _signal(AS_OF + timedelta(days=1), "BearFlag", "Bearish", 99.0),  # Saturday's run, replaced by Sunday's
        _signal(sunday, "CupAndHandle", "Bullish", 91.0),
    ]
    today = market.live_rows([market.stocks[0]], as_of=sunday)[0].iloc[-1]
    assert (today["best_pattern_confidence"], today["best_pattern_direction"], today["num_active_patterns"]) == (0.91, 1.0, 1.0)


def test_repeated_daily_scans_do_not_add_up():
    bars = _bars(np.random.default_rng(1), 260)
    daily = [_signal(d, "BullFlag", "Bullish", 80.0) for d in bars["date"].tail(30)]
    assert build_feature_frame(bars, daily, [], [], None)["num_active_patterns"].iloc[-1] == 1.0


def test_failed_patterns_are_ignored_but_still_replace_the_older_analysis():
    bars = _bars(np.random.default_rng(1), 260)
    days = bars["date"].tolist()
    old = _signal(days[-10], "BullFlag", "Bullish", 80.0)
    failed = _signal(days[-1], "BullFlag", "Bullish", 95.0, status="failed")

    def patterns(*signals):
        row = build_feature_frame(bars, list(signals), [], [], None).iloc[-1]
        return tuple(row[["best_pattern_confidence", "best_pattern_direction", "num_active_patterns"]])

    assert patterns(old, failed) == (0.0, 0.0, 0.0)
    assert patterns(old, failed, _signal(days[-1], "DoubleTop", "Bearish", 60.0)) == (0.6, -1.0, 1.0)


def test_rows_never_use_later_data(market):
    stock = market.stocks[0]
    cut = market.bars[0]["date"].iloc[-40]
    before = market.training_rows(stock)
    for s in market.stocks:
        market.bars[s.Id].loc[market.bars[s.Id]["date"] > cut, ["open", "high", "low", "close"]] *= 3
    market.signals[0] = [s for s in market.signals[0] if s.DetectedDate <= cut]
    after = market.training_rows(stock)
    past = before["date"] <= cut
    pd.testing.assert_frame_equal(before.loc[past, ALL_FEATURES], after.loc[past, ALL_FEATURES])


class _FixedModel:
    def predict_proba(self, X):
        return np.tile([0.6, 0.4], (len(X), 1))


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(model_registry, "xgboost_models", {"SwingTrade": _FixedModel()})
    monkeypatch.setattr(model_registry, "lstm_models", {})
    monkeypatch.setattr(model_registry, "ensemble_weights", {"SwingTrade": {"xgboost": 0.5, "lstm": 0.5}})
    monkeypatch.setattr(model_registry, "calibration_thresholds",
                        {"SwingTrade": {"xgboost": 0.53, "lstm": 0.4, "ensemble": 0.36}})
    monkeypatch.setattr(model_registry, "_normalizer", None)


def _predict(tickers):
    request = predict_router.PredictRequest(
        tickers=tickers, categories=["SwingTrade"], as_of_date=AS_OF, include_shap=False)
    return asyncio.run(predict_router.predict(request, session=None)).predictions


def test_threshold_matches_how_the_score_was_made(market, registry, monkeypatch):
    [p] = _predict(["T0"])
    assert (p.lstm_score, p.ensemble_score, p.optimal_threshold) == (None, 40.0, 53.0)

    monkeypatch.setattr(predict_router, "_lstm_probabilities", lambda c, seqs, n: [0.2] * len(seqs))
    [p] = _predict(["T0"])
    assert (p.lstm_score, p.ensemble_score, p.optimal_threshold) == (20.0, 30.0, 36.0)


def test_more_than_100_tickers_are_accepted(monkeypatch, registry):
    market = Market(monkeypatch, n_stocks=130, n_bars=280)
    assert len(_predict([s.Ticker for s in market.stocks])) == 130
