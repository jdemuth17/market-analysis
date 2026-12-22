"""The .NET scorer relies on the detector's confidence scale and on ATR-based tolerances."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.technicals import PatternType
from services.pattern_detector import PatternDetector


def _prices(seed=1, n=250):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    spread = close * np.abs(rng.normal(0, 0.012, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2025-01-01", periods=n), "open": close, "high": close + spread,
        "low": close - spread, "close": close, "volume": rng.integers(1_000_000, 3_000_000, n),
    })


def test_volatility_is_computed():
    # fillna(method=...) was removed in pandas 3, which silently left this at zero
    assert PatternDetector(_prices()).current_atr > 0


def test_confidence_is_on_a_0_to_100_scale():
    confidences = [p.confidence for seed in range(5)
                   for p in PatternDetector(_prices(seed)).detect_patterns(list(PatternType))]
    assert confidences
    assert min(confidences) > 1
    assert max(confidences) <= 100
