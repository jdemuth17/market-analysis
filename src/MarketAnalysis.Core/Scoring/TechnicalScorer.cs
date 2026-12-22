using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;

namespace MarketAnalysis.Core.Scoring;

/// <summary>
/// Turns detected chart patterns into a 0-100 score: 50 is neutral, above 50 means the patterns
/// lean bullish, below 50 bearish. The app only suggests buys, so bearish patterns lower the score.
/// </summary>
public static class TechnicalScorer
{
    public const double Neutral = 50;

    /// <summary>The last analysis is ignored once it is older than this.</summary>
    public const int MaxAnalysisAgeDays = 7;

    /// <summary>
    /// The detector searches about six months of bars and reports everything it finds, so a pattern
    /// only counts if it ended this close to the day it was detected.
    /// </summary>
    public const int MaxPatternAgeDays = 14;

    // Weight for a pattern whose status is not the one the category looks for.
    private const double OffStageWeight = 0.7;

    // Damps the score when there is little evidence: one pattern alone cannot reach 0 or 100.
    private const double Damping = 1.0;

    public static (double Score, TechnicalSignal? TopSignal) Score(
        ReportCategory category, IReadOnlyCollection<TechnicalSignal> signals, DateOnly asOf)
    {
        var current = CurrentPatterns(signals, asOf);

        double bullish = 0, bearish = 0;
        foreach (var signal in current)
        {
            var evidence = Evidence(category, signal);
            if (signal.Direction == SignalDirection.Bullish) bullish += evidence;
            else if (signal.Direction == SignalDirection.Bearish) bearish += evidence;
        }

        var lean = (bullish - bearish) / (bullish + bearish + Damping); // -1..1
        var score = Neutral + lean * 50;

        // Show the strongest pattern that supports the score, so the two never contradict each other.
        SignalDirection? leaning = lean > 0 ? SignalDirection.Bullish : lean < 0 ? SignalDirection.Bearish : null;
        var top = current
            .Where(s => leaning is null || s.Direction == leaning)
            .OrderByDescending(s => Evidence(category, s))
            .FirstOrDefault();

        return (score, top);
    }

    /// <summary>
    /// Patterns from the latest analysis only (each daily scan stores the same patterns again),
    /// recent, not failed, and at most one per pattern type.
    /// </summary>
    private static List<TechnicalSignal> CurrentPatterns(IReadOnlyCollection<TechnicalSignal> signals, DateOnly asOf)
    {
        var usable = signals.Where(s => s.DetectedDate <= asOf).ToList();
        if (usable.Count == 0) return new();

        var latest = usable.Max(s => s.DetectedDate);
        if (latest < asOf.AddDays(-MaxAnalysisAgeDays)) return new();

        return usable
            .Where(s => s.DetectedDate == latest
                && s.EndDate >= latest.AddDays(-MaxPatternAgeDays)
                && !string.Equals(s.Status, "failed", StringComparison.OrdinalIgnoreCase))
            .GroupBy(s => s.PatternType)
            .Select(g => g.MaxBy(s => s.Confidence)!)
            .ToList();
    }

    /// <summary>0-1. Confidence is stored on the detector's 0-100 scale.</summary>
    private static double Evidence(ReportCategory category, TechnicalSignal signal)
    {
        var confidence = Math.Clamp(signal.Confidence / 100.0, 0, 1);
        var confirmed = string.Equals(signal.Status, "confirmed", StringComparison.OrdinalIgnoreCase);
        var onStage = category switch
        {
            ReportCategory.SwingTrade => !confirmed,   // about to break out
            ReportCategory.ShortTermHold => confirmed, // already broken out
            ReportCategory.LongTermHold => confirmed,
            _ => true,
        };
        return onStage ? confidence : confidence * OffStageWeight;
    }
}
