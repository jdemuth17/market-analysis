"""
Time-based train/validation splits for panel data (many stocks per date).

Splits are made on trading dates, never on row positions, so every stock's rows for one date
land on the same side. A gap ("purge") of `gap_days` trading days is dropped from the end of
the training side: a label for date d looks `horizon` trading days ahead, so without the gap
the last training labels would be computed from prices inside the validation period.
"""
import numpy as np
import pandas as pd

# Trading days each category's label looks ahead. Must match LABEL_CONFIG in
# app/backfill/label_generator.py (checked by tests/test_splits.py).
LABEL_HORIZON_DAYS = {
    "DayTrade": 1,
    "SwingTrade": 5,
    "ShortTermHold": 10,
    "LongTermHold": 30,
}


def purged_time_split(
    dates: pd.Series,
    val_fraction: float = 0.2,
    gap_days: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Boolean masks (train, validation) over `dates`.

    Validation is the most recent `val_fraction` of distinct trading dates. Training is every
    date before it except the last `gap_days` distinct dates.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    unique = np.sort(dates.unique())
    if len(unique) < 2:
        raise ValueError("Need at least two distinct dates to split")

    val_start = min(max(int(len(unique) * (1 - val_fraction)), 1), len(unique) - 1)
    train_end = val_start - gap_days  # exclusive index into unique dates
    if train_end <= 0:
        raise ValueError(f"Gap of {gap_days} trading days leaves no training dates")

    values = dates.values
    train_mask = values < unique[train_end]
    val_mask = values >= unique[val_start]
    return train_mask, val_mask


def purged_walk_forward_folds(
    dates: pd.Series,
    n_splits: int = 5,
    gap_days: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Walk-forward cross-validation folds as (train_idx, val_idx) positional index arrays.

    Distinct dates are cut into n_splits + 1 consecutive blocks. Fold k validates on block
    k + 1 and trains on all earlier blocks minus the last `gap_days` dates before it.
    Folds that would have no training dates are skipped.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    unique = np.sort(dates.unique())
    bounds = np.linspace(0, len(unique), n_splits + 2).astype(int)
    values = dates.values

    folds = []
    for k in range(1, n_splits + 1):
        val_lo, val_hi = bounds[k], bounds[k + 1]
        train_end = val_lo - gap_days
        if train_end <= 0 or val_hi <= val_lo:
            continue
        train_idx = np.flatnonzero(values < unique[train_end])
        val_idx = np.flatnonzero((values >= unique[val_lo]) & (values <= unique[val_hi - 1]))
        if len(train_idx) and len(val_idx):
            folds.append((train_idx, val_idx))
    return folds


def align_on_keys(left: pd.DataFrame, right: pd.DataFrame, keys=("ticker", "date")) -> pd.DataFrame:
    """
    Inner-join two prediction frames on (ticker, date) so each row pairs predictions for the
    same stock on the same day. Raises if either side has duplicate keys.
    """
    keys = list(keys)
    for name, frame in (("left", left), ("right", right)):
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate {keys} rows in {name} predictions")
    left = left.assign(date=pd.to_datetime(left["date"]))
    right = right.assign(date=pd.to_datetime(right["date"]))
    return left.merge(right, on=keys, how="inner")
