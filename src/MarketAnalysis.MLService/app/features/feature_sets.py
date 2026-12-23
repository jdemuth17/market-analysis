"""
Feature column definitions.

ALL_FEATURES is everything the dataset export and live feature builder compute. The models
are trained on a subset chosen by settings.feature_groups: only groups whose history can
be rebuilt exactly for past dates belong in training, or the model learns from placeholder
values in training and then sees real values live.

- technical, sector: rebuilt from price history, valid for any past date.
- fundamental: only today's snapshot is available from Yahoo, so history is all zeros.
- sentiment: only exists from the day the app started recording it.

Sentiment is still recorded and exported so it can be added back (set ML_FEATURE_GROUPS)
once enough real history has built up, and compared against a model without it.
"""
from app.config import settings

TECHNICAL_FEATURES = [
    "rsi_14",
    "macd_signal",
    "macd_histogram",
    "sma20_sma50_ratio",
    "sma50_sma200_ratio",
    "bollinger_pct_b",
    "adx",
    "atr_normalized",
    "stoch_k",
    "stoch_d",
    "obv_slope_5d",
    "volume_ratio_20d",
    "best_pattern_confidence",
    "best_pattern_direction",
    "num_active_patterns",
    "days_since_pattern",
]

FUNDAMENTAL_FEATURES = [
    "pe_ratio",
    "forward_pe",
    "peg_ratio",
    "price_to_book",
    "profit_margin",
    "operating_margin",
    "roe",
    "debt_to_equity",
    "fcf_to_mcap",
    "revenue_per_share",
    "earnings_per_share",
    "beta",
    "dividend_yield",
    "value_score",
    "quality_score",
    "growth_score",
    "safety_score",
]

SENTIMENT_FEATURES = [
    "news_positive",
    "news_negative",
    "news_neutral",
    "reddit_positive",
    "reddit_negative",
    "reddit_neutral",
    "stocktwits_positive",
    "stocktwits_negative",
    "stocktwits_neutral",
    "sentiment_sample_size",
]

SECTOR_FEATURES = [
    "sector_momentum_5d",
    "sector_momentum_10d",
    "sector_momentum_20d",
]

# Not included in total but used for labels
LABEL_COLUMNS = [
    "label_daytrade",       # 1-day return > 2%
    "label_swingtrade",     # 5-day return > 5%
    "label_shorttermhold",  # 10-day return > 8%
    "label_longtermhold",   # 30-day return > 15%
    "return_1d",
    "return_5d",
    "return_10d",
    "return_30d",
]

ALL_FEATURES = TECHNICAL_FEATURES + FUNDAMENTAL_FEATURES + SENTIMENT_FEATURES + SECTOR_FEATURES

FEATURE_GROUPS = {
    "technical": TECHNICAL_FEATURES,
    "fundamental": FUNDAMENTAL_FEATURES,
    "sentiment": SENTIMENT_FEATURES,
    "sector": SECTOR_FEATURES,
}


# Kept in the dataset but never given to a model. The training history is analyzed for patterns every
# 30 bars and live stocks every day, so this counts days since our own last analysis, not anything
# about the stock, and it is always 0 live.
NOT_MODEL_INPUTS = {"days_since_pattern"}


def model_feature_columns(available=None, groups=None) -> list[str]:
    """
    Feature columns the models train on, in ALL_FEATURES order. Restricted to `available`
    columns when given. `groups` defaults to settings.feature_groups.
    """
    groups = settings.feature_groups if groups is None else groups
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}; expected some of {list(FEATURE_GROUPS)}")
    chosen = {c for g in groups for c in FEATURE_GROUPS[g]} - NOT_MODEL_INPUTS
    cols = [c for c in ALL_FEATURES if c in chosen]
    if available is not None:
        available = set(available)
        cols = [c for c in cols if c in available]
    return cols
