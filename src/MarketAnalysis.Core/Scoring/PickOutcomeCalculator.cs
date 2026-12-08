using MarketAnalysis.Core.Enums;

namespace MarketAnalysis.Core.Scoring;

/// <summary>A single daily closing price.</summary>
public readonly record struct DailyClose(DateOnly Date, decimal Close);

/// <summary>
/// Pure functions for working out how a scan pick performed after it was made.
/// Returns are close-to-close over a number of trading days (price bars), not calendar days.
/// </summary>
public static class PickOutcomeCalculator
{
    /// <summary>Horizons, in trading days, at which every pick is measured.</summary>
    public static readonly int[] Horizons = { 1, 5, 10, 30 };

    /// <summary>The horizon each report category is designed for (matches the ML label horizons).</summary>
    public static int PrimaryHorizon(ReportCategory category) => category switch
    {
        ReportCategory.DayTrade => 1,
        ReportCategory.SwingTrade => 5,
        ReportCategory.ShortTermHold => 10,
        ReportCategory.LongTermHold => 30,
        _ => 5,
    };

    /// <summary>
    /// Index of the entry bar: the last bar dated on or before <paramref name="reportDate"/>.
    /// Bars must be sorted by date ascending. Returns -1 if there is no such bar.
    /// </summary>
    public static int FindEntryIndex(IReadOnlyList<DailyClose> bars, DateOnly reportDate)
    {
        int lo = 0, hi = bars.Count - 1, found = -1;
        while (lo <= hi)
        {
            int mid = (lo + hi) / 2;
            if (bars[mid].Date <= reportDate) { found = mid; lo = mid + 1; }
            else hi = mid - 1;
        }
        return found;
    }

    /// <summary>
    /// Return from the close at <paramref name="entryIndex"/> to the close <paramref name="horizon"/> bars later.
    /// Null if that bar does not exist yet or the entry price is not positive.
    /// </summary>
    public static double? ForwardReturn(IReadOnlyList<DailyClose> bars, int entryIndex, int horizon)
    {
        if (entryIndex < 0 || horizon <= 0) return null;
        int exitIndex = entryIndex + horizon;
        if (exitIndex >= bars.Count) return null;

        var entry = bars[entryIndex].Close;
        if (entry <= 0) return null;
        return (double)(bars[exitIndex].Close / entry - 1m);
    }

    /// <summary>
    /// Stock and benchmark returns at <paramref name="horizon"/> trading days after the pick's entry bar.
    /// The benchmark is measured over the same calendar window as the stock: from its last bar on or
    /// before the stock's entry date to its last bar on or before the stock's exit date.
    /// Null unless both are available (the benchmark must have a bar on or after the exit date,
    /// so a benchmark that is behind on data does not produce a short window).
    /// </summary>
    public static (double stock, double benchmark)? Measure(
        IReadOnlyList<DailyClose> stockBars,
        IReadOnlyList<DailyClose> benchmarkBars,
        DateOnly reportDate,
        int horizon)
    {
        int entry = FindEntryIndex(stockBars, reportDate);
        var stockReturn = ForwardReturn(stockBars, entry, horizon);
        if (stockReturn is null) return null;

        var entryDate = stockBars[entry].Date;
        var exitDate = stockBars[entry + horizon].Date;

        if (benchmarkBars.Count == 0 || benchmarkBars[^1].Date < exitDate) return null;
        int benchEntry = FindEntryIndex(benchmarkBars, entryDate);
        int benchExit = FindEntryIndex(benchmarkBars, exitDate);
        if (benchEntry < 0 || benchExit < 0) return null;

        var benchStart = benchmarkBars[benchEntry].Close;
        if (benchStart <= 0) return null;
        var benchReturn = (double)(benchmarkBars[benchExit].Close / benchStart - 1m);

        return (stockReturn.Value, benchReturn);
    }
}
