"""
Chart patterns for swing trades: setups that take about one week to six months to form.

Each pattern is a rule that looks at the bars up to one day and either describes a setup (where it
breaks out, where it is dead) or finds nothing. `track` walks through the days in order: a setup is
forming until a close beyond its breakout level confirms it, or one beyond its fail level kills it.
No rule sees a later bar, so the live scan and the backtest (tools/pattern_backtest.py) run the same code.

Prices are handled as logarithms, so every distance is a percentage and a $5 and a $500 stock are
treated alike. Bearish patterns are the bullish rules applied to the chart turned upside down.
"""

import logging
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import numpy as np
import pandas as pd

from models.technicals import DetectedPattern, PatternStatus, PatternType, SignalDirection

logger = logging.getLogger(__name__)

LOOKBACK_BARS = 190      # longest cup with its handle, plus the warm-up below
WARM_UP_BARS = 40        # days replayed before the last one, to know what already broke out
REPORT_BARS = 10         # a breakout or failure is reported for this many bars
EXPIRE_BARS = 10         # a setup that stops fitting its rule is dropped after this many bars


@dataclass(frozen=True)
class Setup:
    """A pattern in progress. Prices are logarithms, upside down for bearish patterns."""
    start: int           # first bar of the whole pattern
    base: int            # first bar that must be newer than the previous breakout
    breakout: float
    fail: float
    height: float        # expected move after the breakout
    quality: float       # 0-1


class Series:
    """Bars prepared for the rules. Pivot p of order k is only known from bar p + k on."""

    def __init__(self, high, low, close, volume, flipped: bool = False):
        high, low, close = (np.log(np.asarray(a, dtype=float)) for a in (high, low, close))
        self.sign = -1.0 if flipped else 1.0
        self.high, self.low, self.close = (-low, -high, -close) if flipped else (high, low, close)
        self.volume = np.asarray(volume, dtype=float)
        self.n = len(close)
        previous = np.concatenate([self.close[:1], self.close[:-1]])
        true_range = np.maximum(self.high, previous) - np.minimum(self.low, previous)
        self.atr = pd.Series(true_range).rolling(14, min_periods=1).mean().to_numpy()
        self.highs = {k: _pivots(self.high, k) for k in (3, 5)}
        self.lows = {k: _pivots(-self.low, k) for k in (3, 5)}
        self._channels: dict[int, list] = {}

    def pivots(self, side: dict, order: int, first: int, end: int) -> list[int]:
        """Pivots from bar `first` that were already known at bar `end`."""
        found = side[order]
        return found[bisect_left(found, first):bisect_right(found, end - order)]

    def price(self, value: float) -> float:
        return float(np.exp(self.sign * value))

    def channels(self, end: int) -> list:
        """Lines through the highs and lows of the last 12, 8, 5 and 3 weeks that contain the price."""
        if end not in self._channels:
            self._channels[end] = [c for bars in (60, 40, 25, 15) if (c := self._channel(end, bars))]
        return self._channels[end]

    def _channel(self, end: int, bars: int):
        start = end - bars + 1
        if start < 0:
            return None
        tops = self.pivots(self.highs, 3, start, end)
        bottoms = self.pivots(self.lows, 3, start, end)
        if len(tops) < 2 or len(bottoms) < 2:
            return None
        x = np.arange(start, end + 1)
        upper, lower = _line(tops, self.high, x), _line(bottoms, self.low, x)
        width = upper[0] - lower[0]
        if width < max(0.05, 3 * self.atr[end]) or upper[-1] <= lower[-1]:
            return None
        slack = self.atr[end]
        if (self.high[start:end + 1] - upper).max() > slack or (lower - self.low[start:end + 1]).max() > slack:
            return None
        if not lower[-1] < self.close[end] < upper[-1]:
            return None
        touches = min(len(tops) + len(bottoms), 8) / 8
        return start, width, (upper[-1] - upper[0]) / width, (lower[-1] - lower[0]) / width, upper[-1], lower[-1], touches


def _pivots(values: np.ndarray, order: int) -> list[int]:
    """Bars at least as high as the `order` bars on each side."""
    if len(values) < 2 * order + 1:
        return []
    windows = np.lib.stride_tricks.sliding_window_view(values, 2 * order + 1)
    return [int(i) + order for i in np.flatnonzero(windows.argmax(axis=1) == order)]


def _line(points: list[int], values: np.ndarray, x: np.ndarray) -> np.ndarray:
    px = np.asarray(points, dtype=float)
    py = values[points]
    dx = px - px.mean()
    slope = (dx * (py - py.mean())).sum() / (dx * dx).sum()
    return py.mean() + slope * (x - px.mean())


def _slope(values: np.ndarray) -> float:
    x = np.arange(len(values)) - (len(values) - 1) / 2
    return float((x * values).sum() / (x * x).sum())


# ---------- Rules, all written for the bullish case ----------

def _pole(s: Series, end: int, min_rest: int):
    """A strong move up to a peak, then a rest of min_rest to 20 bars that keeps at least half of it."""
    first = end - 20
    if first < 5:
        return None
    peak = first + int(np.argmax(s.high[first:end + 1]))
    if end - peak < min_rest:
        return None
    begin = max(0, peak - 20)
    start = begin + int(np.argmin(s.low[begin:peak]))
    height = s.high[peak] - s.low[start]
    if peak - start < 2 or height < max(0.06, 4 * s.atr[start]):
        return None
    fail = s.high[peak] - height / 2
    if s.low[peak + 1:end + 1].min() < fail:
        return None
    rest_volume = s.volume[peak + 1:end + 1].mean()
    pole_volume = s.volume[start + 1:peak + 1].mean()
    if rest_volume >= pole_volume:
        return None
    drop = s.high[peak] - s.low[peak + 1:end + 1].min()
    quality = 0.4 * (1 - drop / (height / 2)) + 0.3 * min(height / 0.15, 1) + 0.3 * min(2 * (1 - rest_volume / pole_volume), 1)
    return start, peak, height, fail, quality


def _flag(s: Series, end: int) -> Optional[Setup]:
    if (pole := _pole(s, end, min_rest=3)) is None:
        return None
    start, peak, height, fail, quality = pole
    if _slope(s.close[peak + 1:end + 1]) > 0:
        return None
    breakout = s.high[peak + 1:end + 1].max()
    return Setup(start, peak, breakout, fail, height, quality) if s.close[end] < breakout else None


def _pennant(s: Series, end: int) -> Optional[Setup]:
    if (pole := _pole(s, end, min_rest=5)) is None:
        return None
    start, peak, height, fail, quality = pole
    highs, lows = s.high[peak + 1:end + 1], s.low[peak + 1:end + 1]
    if _slope(highs) >= 0 or _slope(lows) <= 0:
        return None
    breakout = highs.max()
    return Setup(start, peak, breakout, fail, height, quality) if s.close[end] < breakout else None


def _channel_setup(fits: Callable[[float, float], bool]) -> Callable[[Series, int], Optional[Setup]]:
    """A narrowing range whose edges move as `fits(top_change, bottom_change)` asks, as shares of its first width."""
    def find(s: Series, end: int) -> Optional[Setup]:
        for start, width, top, bottom, upper, lower, touches in s.channels(end):
            if bottom - top >= 0.3 and fits(top, bottom):
                quality = 0.6 * touches + 0.4 * min((bottom - top) / 0.7, 1)
                return Setup(start, start, upper, lower, width, quality)
        return None
    return find


def _double_bottom(s: Series, end: int) -> Optional[Setup]:
    lows = s.pivots(s.lows, 5, end - 85, end)
    if len(lows) < 2 or lows[0] < 0:
        return None
    second = lows[-1]
    tolerance = max(0.03, s.atr[end])
    for first in reversed(lows[:-1]):
        if not 15 <= second - first <= 60:
            continue
        difference = abs(s.low[first] - s.low[second])
        neckline = s.high[first:second + 1].max()
        bottom = min(s.low[first], s.low[second])
        depth = neckline - bottom
        if difference > tolerance or depth < max(0.05, 3 * s.atr[end]):
            continue
        if s.low[first:end + 1].min() < bottom or not bottom < s.close[end] < neckline:
            continue
        if s.high[max(0, first - 40):first + 1].max() < neckline or s.close[second:end + 1].max() > neckline:
            continue  # nothing to reverse, or it already broke out
        return Setup(first, first, neckline, bottom, depth, 0.5 * (1 - difference / tolerance) + 0.5 * min(depth / 0.15, 1))
    return None


def _inverse_head_and_shoulders(s: Series, end: int) -> Optional[Setup]:
    lows = s.pivots(s.lows, 5, max(0, end - 85), end)
    if len(lows) < 3:
        return None
    left, head, right = lows[-3:]
    shoulders = (s.low[left] + s.low[right]) / 2
    prominence = shoulders - s.low[head]
    difference = abs(s.low[left] - s.low[right])
    if right - left < 15 or difference > 0.05 or prominence < max(0.03, s.atr[end]):
        return None
    neckline = (s.high[left:head + 1].max() + s.high[head:right + 1].max()) / 2
    fail = s.low[right]
    if not fail < s.close[end] < neckline or s.close[right:end + 1].max() > neckline or s.low[right:end + 1].min() < fail:
        return None
    if s.high[max(0, left - 40):left + 1].max() < neckline:
        return None
    return Setup(left, left, neckline, fail, neckline - s.low[head],
                 0.5 * (1 - difference / 0.05) + 0.5 * min(prominence / 0.08, 1))


def _cup_and_handle(s: Series, end: int) -> Optional[Setup]:
    rims = s.pivots(s.highs, 5, max(0, end - 145), end)
    for right in reversed(rims):
        handle = end - right
        if handle > 25:
            return None
        for left in rims:
            length = right - left
            if length < 30:
                break
            if length > 120 or abs(s.high[left] - s.high[right]) > 0.05:
                continue
            bottom_bar = left + int(np.argmin(s.low[left:right + 1]))
            rim = max(s.high[left], s.high[right])
            depth = rim - s.low[bottom_bar]
            if not 0.10 <= depth <= 0.50 or not 0.25 <= (bottom_bar - left) / length <= 0.75:
                continue
            if s.high[left + 1:right].max() > rim:
                continue
            fail = s.high[right] - depth / 2
            if s.low[right:end + 1].min() < fail or not fail < s.close[end] < s.high[right]:
                continue
            balance = 1 - abs(2 * (bottom_bar - left) / length - 1)
            return Setup(left, right, s.high[right], fail, depth, 0.5 * balance + 0.5 * min(depth / 0.25, 1))
    return None


_ascending = _channel_setup(lambda top, bottom: abs(top) <= 0.15 and bottom >= 0.25)
_symmetrical = _channel_setup(lambda top, bottom: top <= -0.15 and bottom >= 0.15)
_falling = _channel_setup(lambda top, bottom: top <= -0.25 and bottom <= -0.1)

# Pattern -> (rule, chart upside down) for each direction it can take
RULES: dict[PatternType, list[tuple[Callable[[Series, int], Optional[Setup]], bool]]] = {
    PatternType.BULL_FLAG: [(_flag, False)],
    PatternType.BEAR_FLAG: [(_flag, True)],
    PatternType.PENNANT: [(_pennant, False), (_pennant, True)],
    PatternType.ASCENDING_TRIANGLE: [(_ascending, False)],
    PatternType.DESCENDING_TRIANGLE: [(_ascending, True)],
    PatternType.SYMMETRICAL_TRIANGLE: [(_symmetrical, False)],
    PatternType.FALLING_WEDGE: [(_falling, False)],
    PatternType.RISING_WEDGE: [(_falling, True)],
    PatternType.DOUBLE_BOTTOM: [(_double_bottom, False)],
    PatternType.DOUBLE_TOP: [(_double_bottom, True)],
    PatternType.INVERSE_HEAD_AND_SHOULDERS: [(_inverse_head_and_shoulders, False)],
    PatternType.HEAD_AND_SHOULDERS: [(_inverse_head_and_shoulders, True)],
    PatternType.CUP_AND_HANDLE: [(_cup_and_handle, False)],
}


@dataclass(frozen=True)
class Event:
    """What is known about a pattern at the close of `bar`."""
    bar: int
    pattern: PatternType
    status: PatternStatus
    direction: SignalDirection
    setup: Setup
    is_new: bool         # the status started on this bar


def track(s: Series, pattern: PatternType, rule, first: int, last: int) -> Iterator[Event]:
    """The pattern's status on each day it has one, from `first` to `last`."""
    neutral = pattern == PatternType.SYMMETRICAL_TRIANGLE
    trend = SignalDirection.BEARISH if s.sign < 0 else SignalDirection.BULLISH
    active: Optional[Setup] = None
    last_fit = resolved = -1
    for bar in range(first, last + 1):
        if active is not None:
            outcome = None
            if s.close[bar] > active.breakout:
                outcome = PatternStatus.CONFIRMED, trend
            elif s.close[bar] < active.fail:
                # A symmetrical triangle can break either way
                outcome = (PatternStatus.CONFIRMED, SignalDirection.BEARISH) if neutral else (PatternStatus.FAILED, trend)
            if outcome:
                yield Event(bar, pattern, *outcome, active, True)
                active, resolved = None, bar
                continue
        found = rule(s, bar)
        is_new = active is None
        if found is not None and found.base > resolved:
            active, last_fit = found, bar
        elif active is not None and bar - last_fit > EXPIRE_BARS:
            active = None
        if active is not None:
            yield Event(bar, pattern, PatternStatus.FORMING, SignalDirection.NEUTRAL if neutral else trend, active, is_new)


class PatternDetector:
    """Finds the chart patterns that matter on the last bar of OHLCV price data."""

    def __init__(self, df: pd.DataFrame, lookback_days: int = LOOKBACK_BARS):
        """
        Args:
            df: DataFrame with columns: date, open, high, low, close, volume, oldest first
            lookback_days: Number of bars to analyze
        """
        df = df.rename(columns=str.lower)
        if "date" in df.columns:
            df = df.set_index("date")
        df = df.dropna(subset=["high", "low", "close"]).tail(lookback_days)
        self.dates = [d.date() for d in pd.to_datetime(df.index)]
        bars = [df[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume")]
        self._series = {flipped: Series(*bars, flipped=flipped) for flipped in (False, True)}

    def detect_patterns(self, patterns: list[PatternType]) -> list[DetectedPattern]:
        """At most one result per pattern: forming now, or broken out or failed in the last few bars."""
        results = []
        for pattern in patterns:
            try:
                events = [e for rule, flipped in RULES.get(pattern, []) if (e := self._latest(pattern, rule, flipped))]
                if events:
                    results.append(max(events, key=lambda e: (e[0].bar, e[0].setup.quality)))
            except Exception as e:
                logger.error(f"Error detecting {pattern}: {e}")
        return [self._describe(*event) for event in results]

    def _latest(self, pattern: PatternType, rule, flipped: bool) -> Optional[tuple[Event, Series]]:
        s = self._series[flipped]
        latest = None
        for event in track(s, pattern, rule, max(0, s.n - 1 - WARM_UP_BARS), s.n - 1):
            latest = event
        if latest is None:
            return None
        age = s.n - 1 - latest.bar
        # A setup that was dropped is not worth reporting; a breakout or failure is, for a while
        return (latest, s) if age <= (0 if latest.status == PatternStatus.FORMING else REPORT_BARS) else None

    def _describe(self, event: Event, s: Series) -> DetectedPattern:
        setup = event.setup
        # A symmetrical triangle that broke down was entered at its lower edge
        broke_down = event.direction == SignalDirection.BEARISH and s.sign > 0
        entry, fail, move = (setup.fail, setup.breakout, -setup.height) if broke_down else (setup.breakout, setup.fail, setup.height)
        return DetectedPattern(
            pattern_type=event.pattern,
            direction=event.direction,
            confidence=round(40 + 60 * float(np.clip(setup.quality, 0, 1)), 1),
            start_date=self.dates[setup.start],
            end_date=self.dates[event.bar],
            key_levels={
                "breakout": round(s.price(entry), 2),
                "fail": round(s.price(fail), 2),
                "target": round(s.price(entry + move), 2),
            },
            status=event.status,
        )
