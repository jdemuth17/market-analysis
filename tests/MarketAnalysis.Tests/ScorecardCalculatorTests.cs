using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Scoring;

namespace MarketAnalysis.Tests;

public class ScorecardCalculatorTests
{
    private static PickOutcome Pick(int day, int rank, double? r5, double? b5,
        ReportCategory category = ReportCategory.SwingTrade, string method = "legacy_weighted") =>
        new(new DateOnly(2026, 11, day), category, method, rank, $"T{day}{rank}",
            null, null, r5, b5, null, null, null, null);

    [Fact]
    public void Build_SummarizesMeasuredPicksAtEachHorizon()
    {
        var picks = new[]
        {
            Pick(2, 1, 0.10, 0.02),   // up, beat
            Pick(2, 2, -0.04, 0.02),  // down, lost
            Pick(3, 1, 0.01, 0.03),   // up, lost
            Pick(3, 2, 0.05, -0.01),  // up, beat
            Pick(4, 1, null, null),   // not measured yet: ignored
        };

        var row = Assert.Single(ScorecardCalculator.Build(picks, maxRank: 10));

        Assert.Equal(ReportCategory.SwingTrade, row.Category);
        Assert.Equal(5, row.HorizonDays);
        Assert.True(row.IsPrimaryHorizon);
        Assert.Equal(4, row.Picks);
        Assert.Equal(2, row.ScanDays);
        Assert.Equal(0.03, row.AvgReturn, 10);
        Assert.Equal(0.03, row.MedianReturn, 10);   // (0.01 + 0.05) / 2
        Assert.Equal(0.015, row.AvgBenchmarkReturn, 10);
        Assert.Equal(0.015, row.AvgExcessReturn, 10);
        Assert.Equal(0.75, row.WinRate, 10);
        Assert.Equal(0.50, row.BeatBenchmarkRate, 10);
    }

    [Fact]
    public void Build_OnlyCountsPicksWithinMaxRank()
    {
        var picks = new[] { Pick(2, 1, 0.10, 0.0), Pick(2, 11, -0.50, 0.0) };

        var row = Assert.Single(ScorecardCalculator.Build(picks, maxRank: 10));

        Assert.Equal(1, row.Picks);
        Assert.Equal(0.10, row.AvgReturn, 10);
    }

    [Fact]
    public void Build_SeparatesCategoriesAndScoringMethods()
    {
        var picks = new[]
        {
            Pick(2, 1, 0.01, 0.0, ReportCategory.SwingTrade, "legacy_weighted"),
            Pick(2, 1, 0.02, 0.0, ReportCategory.SwingTrade, "ml_ensemble"),
            Pick(2, 1, 0.03, 0.0, ReportCategory.DayTrade, "legacy_weighted"),
        };

        var rows = ScorecardCalculator.Build(picks, maxRank: 10);

        Assert.Equal(3, rows.Count);
        Assert.Contains(rows, r => r.Category == ReportCategory.DayTrade && !r.IsPrimaryHorizon);
        Assert.Contains(rows, r => r.ScoringMethod == "ml_ensemble" && r.AvgReturn == 0.02);
    }

    [Fact]
    public void Build_ReturnsNothingWhenNoOutcomesYet()
    {
        Assert.Empty(ScorecardCalculator.Build(new[] { Pick(2, 1, null, null) }, maxRank: 10));
    }
}
