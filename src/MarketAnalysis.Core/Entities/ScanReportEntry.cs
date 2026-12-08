namespace MarketAnalysis.Core.Entities;

public class ScanReportEntry
{
    public long Id { get; set; }

    public int ScanReportId { get; set; }
    public ScanReport ScanReport { get; set; } = null!;

    public int StockId { get; set; }
    public Stock Stock { get; set; } = null!;

    public double CompositeScore { get; set; }
    public double TechnicalScore { get; set; }
    public double FundamentalScore { get; set; }
    public double SentimentScore { get; set; }
    public int Rank { get; set; }

    public decimal? CurrentPrice { get; set; }
    public string? PatternDetected { get; set; }
    public string? Direction { get; set; }

    /// <summary>How this pick was scored: "legacy_weighted" or "ml_ensemble".</summary>
    public string? ScoringMethod { get; set; }

    /// <summary>JSON: which criteria matched, detailed score breakdown.</summary>
    public string Reasoning { get; set; } = "{}";

    // ----- Outcome tracking (filled in by the pick-outcome job) -----

    /// <summary>Trading day whose close is the entry price (last bar on or before the report date).</summary>
    public DateOnly? EntryDate { get; set; }

    /// <summary>Close-to-close return of the pick N trading days after <see cref="EntryDate"/> (0.05 = +5%).</summary>
    public double? Return1d { get; set; }
    public double? Return5d { get; set; }
    public double? Return10d { get; set; }
    public double? Return30d { get; set; }

    /// <summary>Benchmark (SPY) return over the same trading days, for comparison.</summary>
    public double? BenchmarkReturn1d { get; set; }
    public double? BenchmarkReturn5d { get; set; }
    public double? BenchmarkReturn10d { get; set; }
    public double? BenchmarkReturn30d { get; set; }

    public DateTime? OutcomeUpdatedAtUtc { get; set; }
}
