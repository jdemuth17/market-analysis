using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Interfaces;
using MarketAnalysis.Core.Scoring;
using Microsoft.Extensions.Logging;

namespace MarketAnalysis.Infrastructure.Services;

/// <summary>
/// Measures what each scan pick returned 1, 5, 10 and 30 trading days after it was made,
/// next to the benchmark (SPY) over the same days, and builds the scorecard from those results.
/// </summary>
public class PickOutcomeService : IPickOutcomeService
{
    public const string BenchmarkTicker = "SPY";

    /// <summary>Picks older than this are no longer chased for missing outcomes.</summary>
    private const int MaxPendingAgeDays = 400;

    private readonly IScanReportRepository _reportRepo;
    private readonly IPriceHistoryRepository _priceRepo;
    private readonly IStockRepository _stockRepo;
    private readonly IMarketDataIngestionService _ingestion;
    private readonly IScanProgressTracker _scanProgress;
    private readonly ILogger<PickOutcomeService> _logger;

    public PickOutcomeService(
        IScanReportRepository reportRepo,
        IPriceHistoryRepository priceRepo,
        IStockRepository stockRepo,
        IMarketDataIngestionService ingestion,
        IScanProgressTracker scanProgress,
        ILogger<PickOutcomeService> logger)
    {
        _reportRepo = reportRepo;
        _priceRepo = priceRepo;
        _stockRepo = stockRepo;
        _ingestion = ingestion;
        _scanProgress = scanProgress;
        _logger = logger;
    }

    public async Task<PickOutcomeUpdateResult> UpdateOutcomesAsync(CancellationToken cancellationToken = default)
    {
        if (_scanProgress.IsRunning)
        {
            _logger.LogInformation("Pick outcome update skipped: a scan is running");
            return new PickOutcomeUpdateResult(0, 0, true, "A scan is running. Try again when it finishes.");
        }

        var today = DateOnly.FromDateTime(DateTime.UtcNow);
        var pending = await _reportRepo.GetEntriesMissingOutcomesAsync(today.AddDays(-MaxPendingAgeDays));
        if (pending.Count == 0)
        {
            return new PickOutcomeUpdateResult(0, 0, false, "No picks are waiting for outcomes.");
        }

        var oldestReport = pending.Min(e => e.ScanReport.ReportDate);
        _logger.LogInformation("Updating outcomes for {Count} picks (oldest report {Oldest})", pending.Count, oldestReport);

        // 1. Bring prices up to date for the picked stocks and the benchmark.
        var benchmark = await EnsureBenchmarkStockAsync();
        var tickers = pending.Select(e => e.Stock.Ticker)
            .Append(BenchmarkTicker)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            await _ingestion.IngestPriceDataAsync(tickers, PeriodCovering(oldestReport, today));
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            // Measure what we can with prices already stored.
            _logger.LogWarning(ex, "Price refresh failed; measuring outcomes from stored prices only");
        }

        // 2. Measure each pick against the benchmark.
        var from = oldestReport.AddDays(-10); // room to find the entry bar before the report date
        var stockIds = pending.Select(e => e.StockId).Append(benchmark.Id).Distinct();
        var closes = await _priceRepo.GetClosesForStocksAsync(stockIds, from);
        var benchBars = closes.GetValueOrDefault(benchmark.Id) ?? new List<DailyClose>();

        if (benchBars.Count == 0)
        {
            _logger.LogWarning("No {Benchmark} prices stored; cannot measure pick outcomes", BenchmarkTicker);
            return new PickOutcomeUpdateResult(pending.Count, 0, false,
                $"No {BenchmarkTicker} prices available. Is the Python service running?");
        }

        int updated = 0;
        foreach (var entry in pending)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!closes.TryGetValue(entry.StockId, out var bars) || bars.Count == 0) continue;
            if (ApplyOutcomes(entry, bars, benchBars)) updated++;
        }

        await _reportRepo.SaveChangesAsync();
        _logger.LogInformation("Pick outcomes: {Updated} of {Checked} picks gained new results", updated, pending.Count);
        return new PickOutcomeUpdateResult(pending.Count, updated, false, null);
    }

    /// <summary>Fills in any outcome that is now measurable. Returns true if anything changed.</summary>
    internal static bool ApplyOutcomes(ScanReportEntry entry, IReadOnlyList<DailyClose> bars, IReadOnlyList<DailyClose> benchBars)
    {
        var reportDate = entry.ScanReport.ReportDate;
        bool changed = false;

        if (entry.EntryDate is null)
        {
            int idx = PickOutcomeCalculator.FindEntryIndex(bars, reportDate);
            if (idx >= 0) { entry.EntryDate = bars[idx].Date; changed = true; }
        }

        foreach (var horizon in PickOutcomeCalculator.Horizons)
        {
            if (GetReturn(entry, horizon) is not null) continue;
            var outcome = PickOutcomeCalculator.Measure(bars, benchBars, reportDate, horizon);
            if (outcome is null) continue;
            SetReturn(entry, horizon, outcome.Value.stock, outcome.Value.benchmark);
            changed = true;
        }

        if (changed) entry.OutcomeUpdatedAtUtc = DateTime.UtcNow;
        return changed;
    }

    public async Task<ScorecardDto> GetScorecardAsync(int maxRank = 10, int lookbackDays = 365)
    {
        var from = DateOnly.FromDateTime(DateTime.UtcNow).AddDays(-lookbackDays);
        var entries = await _reportRepo.GetEntriesWithOutcomesAsync(from);
        var awaiting = await _reportRepo.CountEntriesAwaitingOutcomeAsync(from);

        var picks = entries
            .Where(e => e.Rank <= maxRank)
            .Select(ToPickOutcome)
            .ToList();

        var rows = ScorecardCalculator.Build(picks, maxRank);
        var recent = picks
            .OrderByDescending(p => p.ReportDate)
            .ThenBy(p => p.Category)
            .ThenBy(p => p.Rank)
            .Take(100)
            .ToList();

        return new ScorecardDto(BenchmarkTicker, from, maxRank, picks.Count, awaiting, rows, recent);
    }

    private static PickOutcome ToPickOutcome(ScanReportEntry e) => new(
        e.ScanReport.ReportDate,
        e.ScanReport.Category,
        e.ScoringMethod ?? "unknown",
        e.Rank,
        e.Stock.Ticker,
        e.Return1d, e.BenchmarkReturn1d,
        e.Return5d, e.BenchmarkReturn5d,
        e.Return10d, e.BenchmarkReturn10d,
        e.Return30d, e.BenchmarkReturn30d);

    /// <summary>
    /// Gets or creates the benchmark stock. A newly created benchmark is marked inactive so it
    /// is never scored as a pick itself; an existing one (e.g. on a watchlist) is left alone.
    /// </summary>
    private async Task<Stock> EnsureBenchmarkStockAsync()
    {
        var existing = await _stockRepo.GetByTickerAsync(BenchmarkTicker);
        if (existing is not null) return existing;

        var created = await _stockRepo.GetOrCreateAsync(BenchmarkTicker, "SPDR S&P 500 ETF (benchmark)");
        created.IsActive = false;
        await _stockRepo.UpdateAsync(created);
        return created;
    }

    /// <summary>Smallest Yahoo period that reaches back past the oldest pending report.</summary>
    internal static string PeriodCovering(DateOnly oldest, DateOnly today)
    {
        var days = today.DayNumber - oldest.DayNumber + 15;
        return days switch
        {
            <= 85 => "3mo",
            <= 175 => "6mo",
            <= 360 => "1y",
            _ => "2y",
        };
    }

    private static double? GetReturn(ScanReportEntry e, int horizon) => horizon switch
    {
        1 => e.Return1d,
        5 => e.Return5d,
        10 => e.Return10d,
        30 => e.Return30d,
        _ => throw new ArgumentOutOfRangeException(nameof(horizon)),
    };

    private static void SetReturn(ScanReportEntry e, int horizon, double stock, double benchmark)
    {
        switch (horizon)
        {
            case 1: e.Return1d = stock; e.BenchmarkReturn1d = benchmark; break;
            case 5: e.Return5d = stock; e.BenchmarkReturn5d = benchmark; break;
            case 10: e.Return10d = stock; e.BenchmarkReturn10d = benchmark; break;
            case 30: e.Return30d = stock; e.BenchmarkReturn30d = benchmark; break;
            default: throw new ArgumentOutOfRangeException(nameof(horizon));
        }
    }
}
