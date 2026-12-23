"""Tests for date-based purged splits, key alignment, feature groups and label horizons."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from app.features.feature_sets import (
    ALL_FEATURES, FUNDAMENTAL_FEATURES, NOT_MODEL_INPUTS, SENTIMENT_FEATURES, SECTOR_FEATURES, TECHNICAL_FEATURES,
    model_feature_columns,
)
from app.models.splits import (
    LABEL_HORIZON_DAYS, align_on_keys, purged_time_split, purged_walk_forward_folds,
)


def _panel(n_dates=100, tickers=("AAA", "BBB", "CCC")):
    dates = pd.bdate_range("2025-01-01", periods=n_dates)
    # interleave tickers per date, like the sorted training dataset
    return pd.DataFrame([(t, d) for d in dates for t in tickers], columns=["ticker", "date"])


def test_split_is_by_date_with_gap():
    df = _panel(100)
    train, val = purged_time_split(df["date"], val_fraction=0.2, gap_days=5)
    dates = np.sort(df["date"].unique())

    # last 20 dates validate, the 5 before them are dropped, the first 75 train
    assert set(df.loc[val, "date"]) == set(dates[80:])
    assert set(df.loc[train, "date"]) == set(dates[:75])
    assert not (train & val).any()
    # every stock of a date is on the same side
    for _, group in df.groupby("date"):
        idx = group.index
        assert train[idx].all() or val[idx].all() or (~train[idx] & ~val[idx]).all()


def test_split_gap_covers_label_horizon():
    df = _panel(200)
    gap = LABEL_HORIZON_DAYS["LongTermHold"]
    train, val = purged_time_split(df["date"], 0.2, gap)
    unique = list(np.sort(df["date"].unique()))
    last_train = unique.index(df.loc[train, "date"].max())
    first_val = unique.index(df.loc[val, "date"].min())
    # a label on the last training date looks `gap` days ahead and must stop before validation
    assert last_train + gap < first_val


def test_split_rejects_gap_that_leaves_no_training():
    with pytest.raises(ValueError):
        purged_time_split(_panel(10)["date"], 0.5, gap_days=5)


def test_walk_forward_folds_move_forward_without_overlap():
    df = _panel(120)
    folds = purged_walk_forward_folds(df["date"], n_splits=5, gap_days=3)
    assert len(folds) == 5
    prev_val_end = None
    for train_idx, val_idx in folds:
        train_max = df.loc[train_idx, "date"].max()
        val_min, val_max = df.loc[val_idx, "date"].min(), df.loc[val_idx, "date"].max()
        unique = list(np.sort(df["date"].unique()))
        assert unique.index(val_min) - unique.index(train_max) == 4  # 3 purged dates between
        if prev_val_end is not None:
            assert val_min > prev_val_end
        prev_val_end = val_max


def test_align_pairs_same_stock_and_day_regardless_of_order():
    xgb = pd.DataFrame({"ticker": ["A", "B", "A"], "date": ["2025-01-02", "2025-01-02", "2025-01-03"],
                        "xgb": [0.1, 0.2, 0.3]})
    lstm = pd.DataFrame({"ticker": ["A", "A", "B"], "date": ["2025-01-03", "2025-01-02", "2025-01-02"],
                         "lstm": [0.9, 0.8, 0.7]})
    paired = align_on_keys(xgb, lstm).sort_values(["ticker", "date"]).reset_index(drop=True)
    assert paired[["xgb", "lstm"]].values.tolist() == [[0.1, 0.8], [0.3, 0.9], [0.2, 0.7]]


def test_align_rejects_duplicate_keys():
    dup = pd.DataFrame({"ticker": ["A", "A"], "date": ["2025-01-02"] * 2, "xgb": [0.1, 0.2]})
    with pytest.raises(ValueError):
        align_on_keys(dup, dup.rename(columns={"xgb": "lstm"}))


def test_default_model_features_exclude_fundamentals_and_sentiment():
    cols = model_feature_columns()
    assert cols == [c for c in TECHNICAL_FEATURES + SECTOR_FEATURES if c not in NOT_MODEL_INPUTS]
    assert not set(cols) & set(FUNDAMENTAL_FEATURES + SENTIMENT_FEATURES)


def test_model_features_follow_groups_and_available_columns():
    cols = model_feature_columns(available=["rsi_14", "news_positive", "pe_ratio"],
                                 groups=["technical", "sentiment"])
    assert cols == ["rsi_14", "news_positive"]
    assert model_feature_columns(groups=list(("technical", "fundamental", "sentiment", "sector"))) == [
        c for c in ALL_FEATURES if c not in NOT_MODEL_INPUTS]
    with pytest.raises(ValueError):
        model_feature_columns(groups=["mood"])


def test_label_horizons_match_label_generator():
    source = open(os.path.join(os.path.dirname(__file__), "..", "app", "backfill", "label_generator.py")).read()
    for category, horizon in LABEL_HORIZON_DAYS.items():
        m = re.search(rf'"{category.lower()}":\s*{{"horizon":\s*(\d+)', source)
        assert m, category
        assert int(m.group(1)) == horizon
