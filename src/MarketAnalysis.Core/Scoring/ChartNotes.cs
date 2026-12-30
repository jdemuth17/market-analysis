using System.Globalization;
using MarketAnalysis.Core.DTOs;

namespace MarketAnalysis.Core.Scoring;

/// <summary>Plain sentences about a stock's chart patterns, for the daily email.</summary>
public static class ChartNotes
{
    private static readonly CultureInfo Us = CultureInfo.GetCultureInfo("en-US");

    /// <summary>
    /// What changed today, then the head-and-shoulders warning, else the levels closest to today's price.
    /// Empty when there is nothing to say.
    /// </summary>
    public static List<string> For(IEnumerable<DetectedPatternDto> patterns, DateOnly today, decimal price)
    {
        var usable = patterns.Where(p => p.KeyLevels.ContainsKey("breakout") && p.KeyLevels.ContainsKey("fail")).ToList();
        var notes = usable.Where(p => p.Status != "forming" && p.EndDate == today).Select(Event).ToList();

        var forming = usable.Where(p => p.Status == "forming").ToList();
        if (forming.FirstOrDefault(p => p.PatternType == "head_and_shoulders") is { } warning)
            notes.Add($"Caution: head and shoulders forming. Stocks lagged the average by about 1.5% over the next month in the 2024-2026 test. {Levels(warning)}");
        else if (notes.Count == 0 && forming.MinBy(p => Math.Abs(p.KeyLevels["breakout"] - (double)price)) is { } nearest)
            notes.Add($"Watch: {Name(nearest)}. {Levels(nearest)}");
        return notes;
    }

    private static string Event(DetectedPatternDto p) => (p.Status, p.Direction) switch
    {
        ("confirmed", "bearish") => $"Broke down out of a {Name(p)} today, below {Money(p, "breakout")}.",
        ("confirmed", _) => $"Broke out of a {Name(p)} today, above {Money(p, "breakout")}.",
        (_, "bearish") => $"A {Name(p)} failed today, closing above {Money(p, "fail")}.",
        _ => $"A {Name(p)} failed today, closing below {Money(p, "fail")}.",
    };

    private static string Levels(DetectedPatternDto p) => p.Direction switch
    {
        "bearish" => $"Breaks down below {Money(p, "breakout")}, fails above {Money(p, "fail")}.",
        "neutral" => $"Breaks out above {Money(p, "breakout")} or down below {Money(p, "fail")}.",
        _ => $"Breaks out above {Money(p, "breakout")}, fails below {Money(p, "fail")}.",
    };

    private static string Name(DetectedPatternDto p) => p.PatternType.Replace('_', ' ');

    private static string Money(DetectedPatternDto p, string level) => p.KeyLevels[level].ToString("C2", Us);
}
