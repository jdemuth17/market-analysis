"""Setups on made-up charts, and that the live scan agrees with walking through history."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.technicals import PatternStatus, PatternType, SignalDirection
from services.pattern_detector import RULES, PatternDetector, Series, track


def _frame(close, volume=1e6):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({"date": pd.bdate_range("2026-01-01", periods=len(close)), "open": close,
                         "high": close * 1.004, "low": close * 0.996, "close": close, "volume": volume})


def _find(frame, pattern):
    found = PatternDetector(frame).detect_patterns([pattern])
    return found[0] if found else None


def _path(*points):
    """Straight lines through (bar, price) points."""
    bars, prices = zip(*points)
    return np.interp(np.arange(bars[-1] + 1), bars, prices)


def _flag(rest, after=(), rest_volume=1e6, price=20.0):
    close = [price] * 100 + list(np.linspace(price * 1.04, price * 1.2, 5))
    close += list(price * 1.2 - price * 0.004 * np.arange(1, rest + 1)) + [price * a for a in after]
    return _frame(close, [1e6] * 100 + [3e6] * 5 + [rest_volume] * (rest + len(after)))


@pytest.mark.parametrize("rest", [3, 4, 7, 15])
def test_flags_from_three_days_up_are_found(rest):
    flag = _find(_flag(rest), PatternType.BULL_FLAG)
    assert (flag.status, flag.direction) == (PatternStatus.FORMING, SignalDirection.BULLISH)
    assert flag.key_levels["fail"] < 24 - 0.08 * rest < flag.key_levels["breakout"] < flag.key_levels["target"]


def test_flag_needs_a_real_rest_on_lower_volume():
    assert _find(_flag(2), PatternType.BULL_FLAG) is None
    assert _find(_flag(7, rest_volume=4e6), PatternType.BULL_FLAG) is None


def test_cheap_and_expensive_stocks_are_treated_alike():
    cheap, expensive = (_find(_flag(7, price=p), PatternType.BULL_FLAG) for p in (5, 500))
    assert cheap.confidence == expensive.confidence
    assert expensive.key_levels["breakout"] == pytest.approx(100 * cheap.key_levels["breakout"], rel=0.01)


def test_breakout_and_failure_are_marked_on_the_day_they_happen():
    broke_out = _find(_flag(7, after=[1.25, 1.27, 1.30]), PatternType.BULL_FLAG)
    assert broke_out.status == PatternStatus.CONFIRMED
    assert broke_out.end_date == pd.bdate_range("2026-01-01", periods=113)[-1].date()
    assert _find(_flag(7, after=[1.05]), PatternType.BULL_FLAG).status == PatternStatus.FAILED


def test_old_breakouts_are_not_reported():
    assert _find(_flag(7, after=[1.25] + [1.25] * 15), PatternType.BULL_FLAG) is None


def test_double_bottom_forms_then_confirms():
    points = [(0, 60), (60, 60), (80, 50), (95, 56), (110, 50), (120, 54)]
    forming = _find(_frame(_path(*points)), PatternType.DOUBLE_BOTTOM)
    assert forming.status == PatternStatus.FORMING
    assert forming.key_levels["breakout"] == pytest.approx(56 * 1.004, abs=0.02)
    assert _find(_frame(_path(*points, (126, 58))), PatternType.DOUBLE_BOTTOM).status == PatternStatus.CONFIRMED


def test_double_top_is_the_mirror_image():
    top = _find(_frame(_path((0, 40), (60, 40), (80, 50), (95, 45), (110, 50), (120, 46.5))), PatternType.DOUBLE_TOP)
    assert top.direction == SignalDirection.BEARISH
    assert top.key_levels["target"] < top.key_levels["breakout"] < 46.5 < top.key_levels["fail"]


def test_six_week_triangle_is_found_inside_a_longer_history():
    swings = [(0, 30), (120, 48), (124, 50), (129, 45), (134, 50), (139, 46.5), (144, 50), (149, 48), (153, 49.3)]
    triangle = _find(_frame(_path(*swings)), PatternType.ASCENDING_TRIANGLE)
    assert triangle.status == PatternStatus.FORMING
    assert triangle.key_levels["breakout"] == pytest.approx(50.2, abs=0.5)


def _random_prices(seed, n=450):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    frame = _frame(close, rng.integers(1_000_000, 3_000_000, n))
    spread = np.abs(rng.normal(0, 0.012, n))
    return frame.assign(high=close * (1 + spread), low=close * (1 - spread))


def test_the_future_never_changes_what_was_known():
    frame = _random_prices(3)
    for flipped in (False, True):
        whole, cut = (Series(*(f[c] for c in ("high", "low", "close", "volume")), flipped=flipped)
                      for f in (frame, frame.iloc[:300]))
        for pattern, rules in RULES.items():
            for rule, side in rules:
                if side == flipped:
                    assert list(track(cut, pattern, rule, 0, 299)) == list(track(whole, pattern, rule, 0, 299))


def test_confidence_and_levels_are_usable():
    found = [p for seed in range(8) for p in PatternDetector(_random_prices(seed)).detect_patterns(list(PatternType))]
    assert found
    for p in found:
        assert 40 <= p.confidence <= 100
        assert set(p.key_levels) == {"breakout", "fail", "target"}


def test_short_history_does_not_crash():
    for bars in (1, 10, 30):
        PatternDetector(_random_prices(1).head(bars)).detect_patterns(list(PatternType))
