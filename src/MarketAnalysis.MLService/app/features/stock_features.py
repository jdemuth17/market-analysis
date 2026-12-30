"""
The one place where model inputs are computed.

Training (app/backfill/label_generator.py) and live scoring (app/features/feature_builder.py) both
call build_feature_frame, so a feature always means the same thing in both. Don't compute a model
input anywhere else.
"""
from datetime import date

import numpy as np
import pandas as pd

from app.features.feature_sets import ALL_FEATURES, FUNDAMENTAL_FEATURES, SENTIMENT_FEATURES, SECTOR_FEATURES

# Bars needed before the first usable row (SMA 200)
WARMUP_BARS = 200

PATTERN_MAX_AGE_DAYS = 60
SENTIMENT_MAX_AGE_DAYS = 90
MIN_SECTOR_PEERS = 3

_DIRECTIONS = {"Bullish": 1.0, "Bearish": -1.0, "Neutral": 0.0}


def technical_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicator features for every row in the price DataFrame.
    Vectorized — no per-row loops.
    """
    df = prices_df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    df["macd_signal"] = signal
    df["macd_histogram"] = macd - signal

    # SMA ratios
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    df["sma20_sma50_ratio"] = sma20 / sma50.replace(0, np.nan)
    df["sma50_sma200_ratio"] = sma50 / sma200.replace(0, np.nan)

    # Bollinger Bands %B
    bb_std = close.rolling(20).std()
    bb_upper = sma20 + 2 * bb_std
    bb_lower = sma20 - 2 * bb_std
    bb_range = bb_upper - bb_lower
    df["bollinger_pct_b"] = (close - bb_lower) / bb_range.replace(0, np.nan)

    # ADX (simplified)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    plus_dm = (high - high.shift()).clip(lower=0)
    minus_dm = (low.shift() - low).clip(lower=0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr14.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr14.replace(0, np.nan))
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    df["adx"] = dx.rolling(14).mean()

    # ATR normalized
    df["atr_normalized"] = atr14 / close.replace(0, np.nan)

    # Stochastic
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    df["stoch_k"] = stoch_k
    df["stoch_d"] = stoch_k.rolling(3).mean()

    # OBV slope (5-day)
    obv = (np.sign(close.diff()) * volume).cumsum()
    df["obv_slope_5d"] = (obv - obv.shift(5)) / 5

    # Volume ratio
    vol_avg = volume.rolling(20).mean()
    df["volume_ratio_20d"] = volume / vol_avg.replace(0, np.nan)

    return df


def sector_momentum(closes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Average 5/10/20-day return of each stock's sector peers (the stock itself excluded).

    closes: columns stock ticker, sector, date, close, with every active stock of each sector.
    Returns {ticker: DataFrame(index=date, columns=SECTOR_FEATURES)}. Stocks with fewer than
    MIN_SECTOR_PEERS peers are left out; build_feature_frame uses 0 for them.
    """
    result: dict[str, pd.DataFrame] = {}
    if closes.empty:
        return result

    for _, group in closes.dropna(subset=["sector"]).groupby("sector"):
        pivot = group.pivot(index="date", columns="ticker", values="close").sort_index()
        if len(pivot.columns) - 1 < MIN_SECTOR_PEERS:
            continue
        averages = {}
        for column, days in zip(SECTOR_FEATURES, (5, 10, 20)):
            returns = pivot / pivot.shift(days) - 1
            count = returns.notna().sum(axis=1)
            # Leave-one-out mean: (sum of all - own) / (count - 1)
            own_count = returns.notna().astype(int)
            peers = own_count.rsub(count, axis=0).replace(0, np.nan)
            averages[column] = (returns.fillna(0.0).rsub(returns.sum(axis=1), axis=0) / peers).fillna(0.0)
        for ticker in pivot.columns:
            result[ticker] = pd.DataFrame({column: frame[ticker] for column, frame in averages.items()})
    return result


def sentiment_from_records(records: list) -> dict:
    """Sentiment feature values from the SentimentScore records of one day."""
    features = {
        "news_positive": 0.5, "news_negative": 0.5, "news_neutral": 0.5,
        "reddit_positive": 0.5, "reddit_negative": 0.5, "reddit_neutral": 0.5,
        "stocktwits_positive": 0.5, "stocktwits_negative": 0.5, "stocktwits_neutral": 0.5,
        "sentiment_sample_size": 0.0,
    }
    if not records:
        return features

    total_samples = 0
    for s in records:
        source = s.Source.lower() if s.Source else ""
        if source in ("news", "reddit", "stocktwits"):
            features[f"{source}_positive"] = float(s.PositiveScore)
            features[f"{source}_negative"] = float(s.NegativeScore)
            features[f"{source}_neutral"] = float(s.NeutralScore)
            total_samples += s.SampleSize

    features["sentiment_sample_size"] = float(total_samples)
    return features


def _pattern_features(dates: pd.Series, signals: list) -> pd.DataFrame:
    """
    Patterns found by the most recent analysis on or before each date.

    Only the latest analysis counts: the daily scan stores the same patterns again every day, while
    the training history is analyzed every 30 bars, so adding up analyses would not be comparable.
    Failed patterns are left out, but an analysis that found only those still replaces the one before it.
    """
    columns = ["best_pattern_confidence", "best_pattern_direction", "num_active_patterns", "days_since_pattern"]
    defaults = pd.DataFrame([[0.0, 0.0, 0.0, float(PATTERN_MAX_AGE_DAYS)]] * len(dates), columns=columns)
    if not signals:
        return defaults

    by_day: dict[date, list] = {}
    for signal in signals:
        by_day.setdefault(signal.DetectedDate, []).append(signal)
    rows = []
    for day in sorted(by_day):
        live = [s for s in by_day[day] if (s.Status or "").lower() != "failed"]
        if not live:
            rows.append({"analyzed": pd.Timestamp(day), "best_pattern_confidence": 0.0, "best_pattern_direction": 0.0,
                         "num_active_patterns": 0.0})
            continue
        best = max(live, key=lambda s: (s.Confidence, s.PatternType))
        rows.append({
            "analyzed": pd.Timestamp(day),
            "best_pattern_confidence": best.Confidence / 100.0,
            "best_pattern_direction": _DIRECTIONS.get(best.Direction, 0.0),
            "num_active_patterns": float(len({s.PatternType for s in live})),
        })
    merged = _latest_before(dates, pd.DataFrame(rows), "analyzed", PATTERN_MAX_AGE_DAYS)
    merged["days_since_pattern"] = (merged["day"] - merged["analyzed"]).dt.days.where(merged["num_active_patterns"] > 0)
    return merged[columns].astype(float).fillna(defaults)


def _latest_before(dates: pd.Series, records: pd.DataFrame, on: str, max_age_days: int | None) -> pd.DataFrame:
    """For each date, the last record on or before it (and at most max_age_days old)."""
    left = pd.DataFrame({"day": pd.to_datetime(dates).astype("datetime64[ns]").values})
    records = records.sort_values(on)
    records[on] = records[on].astype("datetime64[ns]")
    return pd.merge_asof(
        left, records, left_on="day", right_on=on, direction="backward",
        tolerance=pd.Timedelta(days=max_age_days) if max_age_days is not None else None)


def _fundamental_row(f) -> dict:
    def number(value, default=0.0):
        return float(value) if value else default

    market_cap = number(f.MarketCap)
    return {
        "pe_ratio": number(f.PeRatio),
        "forward_pe": number(f.ForwardPe),
        "peg_ratio": number(f.PegRatio),
        "price_to_book": number(f.PriceToBook),
        "profit_margin": number(f.ProfitMargin),
        "operating_margin": number(f.OperatingMargin),
        "roe": number(f.ReturnOnEquity),
        "debt_to_equity": number(f.DebtToEquity),
        "fcf_to_mcap": number(f.FreeCashFlow) / market_cap if market_cap > 0 else 0.0,
        "revenue_per_share": number(f.RevenuePerShare),
        "earnings_per_share": number(f.EarningsPerShare),
        "beta": number(f.Beta, 1.0),
        "dividend_yield": number(f.DividendYield),
        "value_score": number(f.ValueScore, 50.0) / 100.0,
        "quality_score": number(f.QualityScore, 50.0) / 100.0,
        "growth_score": number(f.GrowthScore, 50.0) / 100.0,
        "safety_score": number(f.SafetyScore, 50.0) / 100.0,
    }


def _fundamental_features(dates: pd.Series, snapshots: list) -> pd.DataFrame:
    """The most recent snapshot on or before each date; 0 before the first one."""
    if not snapshots:
        return pd.DataFrame(0.0, index=range(len(dates)), columns=FUNDAMENTAL_FEATURES)
    rows = pd.DataFrame([{"snapshot": pd.Timestamp(f.SnapshotDate), **_fundamental_row(f)} for f in snapshots])
    return _latest_before(dates, rows, "snapshot", None)[FUNDAMENTAL_FEATURES].fillna(0.0)


def _sentiment_features(dates: pd.Series, records: list) -> pd.DataFrame:
    """Mood from the most recent recorded day; neutral 0.5 when there is none."""
    defaults = pd.DataFrame([sentiment_from_records([])] * len(dates))[SENTIMENT_FEATURES]
    if not records:
        return defaults
    by_day: dict[date, list] = {}
    for record in records:
        by_day.setdefault(record.AnalysisDate, []).append(record)
    rows = pd.DataFrame([{"recorded": pd.Timestamp(d), **sentiment_from_records(r)} for d, r in by_day.items()])
    return _latest_before(dates, rows, "recorded", SENTIMENT_MAX_AGE_DAYS)[SENTIMENT_FEATURES].fillna(defaults)


def build_feature_frame(
    prices: pd.DataFrame,
    signals: list,
    fundamentals: list,
    sentiments: list,
    momentum: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    ALL_FEATURES for every bar in `prices` (columns date, open, high, low, close, volume), next to
    the original columns. Each row only uses data from its own date or earlier. The first
    WARMUP_BARS rows are not usable as model input.
    """
    df = technical_features(prices.sort_values("date").reset_index(drop=True))
    days = df["date"]
    parts = [
        _pattern_features(days, signals),
        _fundamental_features(days, fundamentals),
        _sentiment_features(days, sentiments),
    ]
    if momentum is not None:
        parts.append(momentum.reindex(days).fillna(0.0).reset_index(drop=True))
    else:
        parts.append(pd.DataFrame(0.0, index=range(len(df)), columns=SECTOR_FEATURES))
    df = pd.concat([df, *parts], axis=1)
    df[ALL_FEATURES] = df[ALL_FEATURES].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return df
