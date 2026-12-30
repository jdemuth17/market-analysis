using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Enums;

namespace MarketAnalysis.Core.Interfaces;

/// <summary>HTTP client for communicating with the Python FastAPI service.</summary>
public interface IPythonServiceClient
{
    Task<FetchPricesResponseDto> FetchPricesAsync(List<string> tickers, string period = "6mo", string interval = "1d");
    Task<FetchFundamentalsResponseDto> FetchFundamentalsAsync(List<string> tickers);
    Task<TechnicalAnalysisResponseDto> RunFullTechnicalAnalysisAsync(
        string ticker, List<OHLCVBarDto> bars,
        List<IndicatorType> indicators, List<PatternType> patterns, int lookbackDays = 190);
    Task<FullSentimentResponseDto> RunSentimentPipelineAsync(
        List<string> tickers, List<SentimentSource> sources, int maxItemsPerSource = 30, bool lowResourceMode = false);
    Task<FundamentalScoreDto> ScoreFundamentalsAsync(FundamentalDataDto data);
    Task<BatchFundamentalScoreResponseDto> ScoreFundamentalsBatchAsync(List<FundamentalDataDto> items);
    Task<List<string>> GetTickerListAsync(string indexName);
    Task<bool> HealthCheckAsync();
    Task<AiAnalysisResponseDto> GenerateAiReportAsync(AiAnalysisRequestDto request);
    Task<TradeLevelDto> GenerateTradeLevelsAsync(AiAnalysisRequestDto request);
    Task<List<AiBatchReportItemDto>> GenerateBatchReportsAsync(List<AiAnalysisRequestDto> requests);
    Task<List<MoveReasonDto>> ExplainMovesAsync(List<MoveRequestDto> moves);
}

/// <summary>Orchestrates data ingestion from Python service to database.</summary>
public interface IMarketDataIngestionService
{
    Task IngestPriceDataAsync(List<string> tickers, string period = "1y");
    Task IngestFundamentalsAsync(List<string> tickers);
    Task IngestTechnicalsAsync(List<string> tickers, Entities.UserScanConfig config);
    Task IngestSentimentAsync(List<string> tickers, Entities.UserScanConfig config);
}

/// <summary>Generates scan reports by scoring and classifying stocks.</summary>
public interface IReportGenerationService
{
    Task<List<Entities.ScanReport>> GenerateReportsAsync(Entities.UserScanConfig config, DateOnly reportDate);
}

/// <summary>Runs the full daily scan pipeline.</summary>
public interface IDailyScanService
{
    Task RunFullScanAsync(CancellationToken cancellationToken = default);
}

/// <summary>Emails how the watchlist did today and why.</summary>
public interface IDailyEmailService
{
    /// <summary>Settings still to fill in before an email can be sent; empty when ready.</summary>
    IReadOnlyList<string> MissingSettings { get; }

    /// <summary>The scheduled run: does nothing until it is set up, and skips days without trading.</summary>
    Task RunScheduledAsync(CancellationToken cancellationToken = default);

    /// <summary>Sends one for the latest trading day, whatever day or time it is.</summary>
    Task<DTOs.DailyEmailResult> SendNowAsync(CancellationToken cancellationToken = default);
}

/// <summary>HTTP client for communicating with the ML scoring service.</summary>
public interface IMLServiceClient
{
    Task<MLPredictResponseDto> PredictAsync(List<string> tickers, List<ReportCategory> categories, bool includeShap = true);
    Task<MLPerformanceResponseDto> GetPerformanceAsync();
    Task<MLMonitorResponseDto> GetMonitoringStatusAsync();
    Task<bool> HealthCheckAsync();
}

/// <summary>Triggers ML model retraining via the ML service (backfill + train).</summary>
public interface IMLRetrainingService
{
    Task RunRetrainingAsync(List<string> models, CancellationToken cancellationToken = default);
    MLRetrainingStatusDto GetStatus();
}

/// <summary>Thread-safe singleton that tracks scan progress for UI polling.</summary>
public interface IScanProgressTracker
{
    bool IsRunning { get; }
    string CurrentStep { get; }
    int CurrentStepNumber { get; }
    int TotalSteps { get; }
    int TickersProcessed { get; }
    int TotalTickers { get; }
    double OverallPercentage { get; }
    DateTime? StartedAtUtc { get; }
    DateTime? CompletedAtUtc { get; }
    string? ErrorMessage { get; }

    void Start(int totalTickers, int totalSteps = 6);
    void UpdateTotalTickers(int totalTickers);
    void SetStep(int stepNumber, string stepName);
    void IncrementTicker();
    void Complete();
    void Fail(string errorMessage);
}

/// <summary>Evaluates AI predictions at 5/10/30 day horizons.</summary>
public interface IPredictionEvaluationService
{
    Task EvaluateAsync(CancellationToken cancellationToken = default);
    Task<DTOs.PredictionAccuracyDto> GetAccuracyAsync();
}

/// <summary>
/// Tracks how scan picks performed afterwards (vs. a benchmark) and summarizes it as a scorecard.
/// </summary>
public interface IPickOutcomeService
{
    /// <summary>Fetches recent prices and fills in any pick returns that can now be measured.</summary>
    Task<DTOs.PickOutcomeUpdateResult> UpdateOutcomesAsync(CancellationToken cancellationToken = default);

    /// <summary>Scorecard for picks ranked <paramref name="maxRank"/> or better from the last <paramref name="lookbackDays"/> days.</summary>
    Task<DTOs.ScorecardDto> GetScorecardAsync(int maxRank = 10, int lookbackDays = 365);
}
