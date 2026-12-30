"""
How did each chart pattern do in the past? Runs the live detector over old prices.

    python tools/pattern_backtest.py [--years 3] [--prices prices.pkl]

A breakout is seen after the close, so the trade starts at the next morning's open and ends at the
close 5, 10 or 20 trading days later. Two comparisons, both over the same days:
  vs S&P     the stock minus SPY
  vs others  the stock minus the average of all tested stocks. The lists hold today's index members,
             which did well to still be there, so this is the fairer test of the pattern itself.
The range is a 95% interval that resamples whole months, because breakouts come in clusters.
Trading costs are not included.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.technicals import PatternStatus, SignalDirection
from services.pattern_detector import LOOKBACK_BARS, RULES, Series, track

HORIZONS = (5, 10, 20)
MARKET = "SPY"


def load_prices(path: str | None, years: float) -> pd.DataFrame:
    if path and os.path.exists(path):
        return pd.read_pickle(path)
    import yfinance as yf
    from utils.ticker_lists import get_nasdaq100_tickers, get_sp500_tickers

    tickers = sorted({t.replace(".", "-") for t in get_sp500_tickers() + get_nasdaq100_tickers()} | {MARKET})
    start = pd.Timestamp.today().normalize() - pd.DateOffset(days=int(years * 365.25) + 300)
    frames = []
    for i in range(0, len(tickers), 75):
        data = yf.download(tickers[i:i + 75], start=start, group_by="ticker", progress=False, auto_adjust=True)
        for ticker in tickers[i:i + 75]:
            if ticker in data and data[ticker]["Close"].notna().any():
                frame = data[ticker].dropna().reset_index().rename(columns=str.lower)
                frames.append(frame.assign(ticker=ticker))
    prices = pd.concat(frames, ignore_index=True)
    if path:
        prices.to_pickle(path)
    return prices


def find_events(job) -> list[dict]:
    ticker, frame = job
    bars = [frame[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume")]
    series = {flipped: Series(*bars, flipped=flipped) for flipped in (False, True)}
    dates = frame["date"].to_numpy()
    events = []
    for pattern, rules in RULES.items():
        for rule, flipped in rules:
            for e in track(series[flipped], pattern, rule, 0, len(frame) - 1):
                if e.is_new and e.bar >= LOOKBACK_BARS:
                    events.append({"ticker": ticker, "date": dates[e.bar], "pattern": pattern.value,
                                   "status": e.status.value, "direction": e.direction.value,
                                   "bars": e.bar - e.setup.start, "quality": e.setup.quality})
    return events


def forward_returns(prices: pd.DataFrame) -> dict[int, tuple[pd.DataFrame, pd.Series, pd.Series]]:
    """Per horizon: each stock's return after each day, SPY's, and the average stock's."""
    opens = prices.pivot(index="date", columns="ticker", values="open")
    closes = prices.pivot(index="date", columns="ticker", values="close")
    result = {}
    for days in HORIZONS:
        returns = closes.shift(-days) / opens.shift(-1) - 1
        result[days] = returns, returns[MARKET], returns.drop(columns=MARKET).mean(axis=1)
    return result


def interval(values: pd.Series, months: pd.Series, rng) -> tuple[float, float]:
    groups = values.groupby(months.to_numpy())
    totals, counts = groups.sum().to_numpy(), groups.count().to_numpy()
    picks = rng.integers(0, len(totals), (2000, len(totals)))
    means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(events: pd.DataFrame, returns: dict, by: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for days, (stock, market, average) in returns.items():
        own = pd.Series(stock.stack(), name="own")
        e = events.join(own, on=["date", "ticker"]).dropna(subset=["own"])
        e = e.assign(vs_market=e.own - e.date.map(market), vs_others=e.own - e.date.map(average))
        for key, g in e.groupby(by):
            low, high = interval(g.vs_others, g.date.dt.to_period("M"), rng)
            half = g.date < events.date.min() + (events.date.max() - events.date.min()) / 2
            rows.append({**dict(zip(by, key)), "days": days, "trades": len(g), "months": g.date.dt.to_period("M").nunique(),
                         "own%": g.own.mean() * 100, "beat S&P%": (g.vs_market > 0).mean() * 100,
                         "vs S&P": g.vs_market.mean() * 100, "vs others": g.vs_others.mean() * 100,
                         "low": low * 100, "high": high * 100,
                         "1st half": g.vs_others[half].mean() * 100, "2nd half": g.vs_others[~half].mean() * 100})
    return pd.DataFrame(rows).sort_values(by + ["days"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=float, default=3)
    parser.add_argument("--prices", help="file to keep the downloaded prices in")
    parser.add_argument("--events", help="also save every pattern found to this CSV file")
    args = parser.parse_args()

    prices = load_prices(args.prices, args.years)
    prices["date"] = pd.to_datetime(prices["date"])
    jobs = [(t, g.sort_values("date")) for t, g in prices.groupby("ticker") if t != MARKET]
    with ProcessPoolExecutor() as pool:
        events = pd.DataFrame([e for found in pool.map(find_events, jobs, chunksize=8) for e in found])
    events = events[events.date >= prices.date.max() - pd.DateOffset(days=int(args.years * 365.25))]
    if args.events:
        events.to_csv(args.events, index=False)

    returns = forward_returns(prices)
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30, "display.precision", 2)
    print(f"{len(jobs)} stocks, {events.date.min():%Y-%m-%d} to {prices.date.max():%Y-%m-%d}")
    outcome = events[events.status != PatternStatus.FORMING.value].groupby(["pattern", "status"]).size().unstack(fill_value=0)
    print("\nHow many setups broke out or failed\n", outcome)
    print("\nAfter a breakout (bearish: a negative number means it worked)")
    print(summarize(events[events.status == PatternStatus.CONFIRMED.value], returns, ["direction", "pattern"]).to_string(index=False))
    print("\nBought when the setup was first seen, before any breakout")
    print(summarize(events[(events.status == PatternStatus.FORMING.value)
                           & (events.direction != SignalDirection.NEUTRAL.value)], returns, ["direction", "pattern"]).to_string(index=False))


if __name__ == "__main__":
    main()
