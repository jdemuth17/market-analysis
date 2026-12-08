using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Scoring;
using MarketAnalysis.Infrastructure.Services;

namespace MarketAnalysis.Tests;

public class PickOutcomeServiceTests
{
    private static List<DailyClose> Series(DateOnly start, decimal first, int count, decimal step)
    {
        var bars = new List<DailyClose>();
        var date = start;
        var close = first;
        while (bars.Count < count)
        {
            if (date.DayOfWeek is not DayOfWeek.Saturday and not DayOfWeek.Sunday)
            {
                bars.Add(new DailyClose(date, close));
                close += step;
            }
            date = date.AddDays(1);
        }
        return bars;
    }

    private static ScanReportEntry Entry(DateOnly reportDate) => new()
    {
        ScanReport = new ScanReport { ReportDate = reportDate, Category = ReportCategory.SwingTrade },
        Stock = new Stock { Ticker = "ABC" },
    };

    [Fact]
    public void ApplyOutcomes_FillsHorizonsThatHavePassedAndIsIdempotent()
    {
        var start = new DateOnly(2026, 11, 2); // Monday
        var stock = Series(start, 100m, 12, 1m);  // 12 trading days
        var spy = Series(start, 400m, 12, 2m);
        var entry = Entry(start);

        Assert.True(PickOutcomeService.ApplyOutcomes(entry, stock, spy));

        Assert.Equal(start, entry.EntryDate);
        Assert.Equal(0.01, entry.Return1d!.Value, 10);
        Assert.Equal(0.005, entry.BenchmarkReturn1d!.Value, 10);
        Assert.Equal(0.05, entry.Return5d!.Value, 10);
        Assert.Equal(0.10, entry.Return10d!.Value, 10);
        Assert.Null(entry.Return30d);              // only 11 bars after entry
        Assert.NotNull(entry.OutcomeUpdatedAtUtc);

        Assert.False(PickOutcomeService.ApplyOutcomes(entry, stock, spy)); // nothing new
    }

    [Fact]
    public void ApplyOutcomes_DoesNotOverwriteExistingResults()
    {
        var start = new DateOnly(2026, 11, 2);
        var entry = Entry(start);
        entry.Return1d = 0.5;
        entry.BenchmarkReturn1d = 0.0;

        PickOutcomeService.ApplyOutcomes(entry, Series(start, 100m, 3, 1m), Series(start, 400m, 3, 1m));

        Assert.Equal(0.5, entry.Return1d);
    }

    [Theory]
    [InlineData(30, "3mo")]
    [InlineData(100, "6mo")]
    [InlineData(200, "1y")]
    [InlineData(380, "2y")]
    public void PeriodCovering_ReachesBackPastOldestReport(int daysAgo, string expected)
    {
        var today = new DateOnly(2026, 12, 8);
        Assert.Equal(expected, PickOutcomeService.PeriodCovering(today.AddDays(-daysAgo), today));
    }
}
