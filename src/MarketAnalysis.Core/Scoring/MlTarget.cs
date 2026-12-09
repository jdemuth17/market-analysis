using MarketAnalysis.Core.Enums;

namespace MarketAnalysis.Core.Scoring;

/// <summary>
/// What the ML models were trained to predict for each report category. Must match
/// LABEL_CONFIG in MarketAnalysis.MLService/app/backfill/label_generator.py.
/// </summary>
public static class MlTarget
{
    public static (double MinGain, int TradingDays) For(ReportCategory category) => category switch
    {
        ReportCategory.DayTrade => (0.02, 1),
        ReportCategory.SwingTrade => (0.05, 5),
        ReportCategory.ShortTermHold => (0.08, 10),
        ReportCategory.LongTermHold => (0.15, 30),
        _ => throw new ArgumentOutOfRangeException(nameof(category)),
    };

    /// <summary>For example "a rise of more than 5% within 5 trading days".</summary>
    public static string Describe(ReportCategory category)
    {
        var (gain, days) = For(category);
        return $"a rise of more than {gain * 100:0}% within {days} trading day{(days == 1 ? "" : "s")}";
    }
}
