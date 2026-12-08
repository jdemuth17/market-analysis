using MarketAnalysis.Core.Enums;

namespace MarketAnalysis.Core.Scoring;

/// <summary>One pick with whatever outcomes are known so far.</summary>
public record PickOutcome(
    DateOnly ReportDate,
    ReportCategory Category,
    string ScoringMethod,
    int Rank,
    string Ticker,
    double? Return1d, double? Benchmark1d,
    double? Return5d, double? Benchmark5d,
    double? Return10d, double? Benchmark10d,
    double? Return30d, double? Benchmark30d)
{
    public (double stock, double benchmark)? At(int horizon) => horizon switch
    {
        1 when Return1d is { } r && Benchmark1d is { } b => (r, b),
        5 when Return5d is { } r && Benchmark5d is { } b => (r, b),
        10 when Return10d is { } r && Benchmark10d is { } b => (r, b),
        30 when Return30d is { } r && Benchmark30d is { } b => (r, b),
        _ => null,
    };
}

/// <summary>Aggregate performance of one group of picks at one horizon.</summary>
public record ScorecardRow(
    ReportCategory Category,
    string ScoringMethod,
    int HorizonDays,
    bool IsPrimaryHorizon,
    int Picks,
    int ScanDays,
    double AvgReturn,
    double MedianReturn,
    double AvgBenchmarkReturn,
    double AvgExcessReturn,
    double WinRate,
    double BeatBenchmarkRate);

public static class ScorecardCalculator
{
    /// <summary>
    /// Groups picks by category, scoring method and horizon, keeping only picks ranked
    /// <paramref name="maxRank"/> or better, and summarizes those with a known outcome.
    /// Groups with no measured picks are left out.
    /// </summary>
    public static List<ScorecardRow> Build(IEnumerable<PickOutcome> picks, int maxRank)
    {
        var rows = new List<ScorecardRow>();
        var eligible = picks.Where(p => p.Rank <= maxRank).ToList();

        foreach (var group in eligible.GroupBy(p => (p.Category, p.ScoringMethod)))
        {
            foreach (var horizon in PickOutcomeCalculator.Horizons)
            {
                var measured = group
                    .Select(p => (pick: p, outcome: p.At(horizon)))
                    .Where(x => x.outcome is not null)
                    .Select(x => (x.pick, stock: x.outcome!.Value.stock, bench: x.outcome!.Value.benchmark))
                    .ToList();

                if (measured.Count == 0) continue;

                var returns = measured.Select(m => m.stock).ToList();
                rows.Add(new ScorecardRow(
                    Category: group.Key.Category,
                    ScoringMethod: group.Key.ScoringMethod,
                    HorizonDays: horizon,
                    IsPrimaryHorizon: horizon == PickOutcomeCalculator.PrimaryHorizon(group.Key.Category),
                    Picks: measured.Count,
                    ScanDays: measured.Select(m => m.pick.ReportDate).Distinct().Count(),
                    AvgReturn: returns.Average(),
                    MedianReturn: Median(returns),
                    AvgBenchmarkReturn: measured.Average(m => m.bench),
                    AvgExcessReturn: measured.Average(m => m.stock - m.bench),
                    WinRate: measured.Count(m => m.stock > 0) / (double)measured.Count,
                    BeatBenchmarkRate: measured.Count(m => m.stock > m.bench) / (double)measured.Count));
            }
        }

        return rows
            .OrderBy(r => r.Category)
            .ThenBy(r => r.ScoringMethod)
            .ThenBy(r => r.HorizonDays)
            .ToList();
    }

    private static double Median(List<double> values)
    {
        var sorted = values.OrderBy(v => v).ToList();
        int mid = sorted.Count / 2;
        return sorted.Count % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
    }
}
