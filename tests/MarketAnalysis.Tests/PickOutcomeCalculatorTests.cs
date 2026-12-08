using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Scoring;

namespace MarketAnalysis.Tests;

public class PickOutcomeCalculatorTests
{
    private static DateOnly D(int month, int day) => new(2026, month, day);

    // Mon 2 Nov .. Fri 13 Nov 2026, weekdays only
    private static List<DailyClose> Bars(params (int month, int day, decimal close)[] bars) =>
        bars.Select(b => new DailyClose(D(b.month, b.day), b.close)).ToList();

    [Fact]
    public void FindEntryIndex_UsesLastBarOnOrBeforeReportDate()
    {
        var bars = Bars((11, 5, 10m), (11, 6, 11m), (11, 9, 12m));

        Assert.Equal(1, PickOutcomeCalculator.FindEntryIndex(bars, D(11, 6)));  // exact
        Assert.Equal(1, PickOutcomeCalculator.FindEntryIndex(bars, D(11, 8)));  // Sunday -> Friday
        Assert.Equal(2, PickOutcomeCalculator.FindEntryIndex(bars, D(11, 30))); // after last bar
        Assert.Equal(-1, PickOutcomeCalculator.FindEntryIndex(bars, D(11, 4))); // before first bar
    }

    [Fact]
    public void ForwardReturn_CountsTradingBarsNotCalendarDays()
    {
        var bars = Bars((11, 6, 100m), (11, 9, 102m), (11, 10, 99m), (11, 11, 110m));

        Assert.Equal(0.02, PickOutcomeCalculator.ForwardReturn(bars, 0, 1)!.Value, 10);
        Assert.Equal(0.10, PickOutcomeCalculator.ForwardReturn(bars, 0, 3)!.Value, 10);
        Assert.Null(PickOutcomeCalculator.ForwardReturn(bars, 0, 4)); // not traded yet
        Assert.Null(PickOutcomeCalculator.ForwardReturn(bars, -1, 1));
    }

    [Fact]
    public void Measure_BenchmarkUsesSameCalendarWindowAsStock()
    {
        // Stock has no bar on 11/10 (halted); its 2-bar exit is therefore 11/11.
        var stock = Bars((11, 6, 50m), (11, 9, 51m), (11, 11, 55m));
        var spy = Bars((11, 6, 400m), (11, 9, 404m), (11, 10, 408m), (11, 11, 412m), (11, 12, 420m));

        var result = PickOutcomeCalculator.Measure(stock, spy, D(11, 6), 2);

        Assert.NotNull(result);
        Assert.Equal(0.10, result!.Value.stock, 10);
        Assert.Equal(0.03, result.Value.benchmark, 10); // 400 -> 412, not 400 -> 408
    }

    [Fact]
    public void Measure_IsNullWhenBenchmarkHasNotReachedExitDate()
    {
        var stock = Bars((11, 6, 50m), (11, 9, 51m));
        var spy = Bars((11, 6, 400m));

        Assert.Null(PickOutcomeCalculator.Measure(stock, spy, D(11, 6), 1));
    }

    [Theory]
    [InlineData(ReportCategory.DayTrade, 1)]
    [InlineData(ReportCategory.SwingTrade, 5)]
    [InlineData(ReportCategory.ShortTermHold, 10)]
    [InlineData(ReportCategory.LongTermHold, 30)]
    public void PrimaryHorizon_MatchesCategory(ReportCategory category, int expected) =>
        Assert.Equal(expected, PickOutcomeCalculator.PrimaryHorizon(category));
}
