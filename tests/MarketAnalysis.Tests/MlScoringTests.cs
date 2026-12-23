using System.Net;
using System.Net.Http.Json;
using System.Reflection;
using System.Text.Json;
using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Interfaces;
using MarketAnalysis.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;

namespace MarketAnalysis.Tests;

public class MlScoringTests
{
    private sealed class FakeMlService : HttpMessageHandler
    {
        public List<int> RequestSizes { get; } = new();
        public int? FailOnRequest { get; init; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            var body = await request.Content!.ReadFromJsonAsync<JsonElement>(cancellationToken: ct);
            var tickers = body.GetProperty("tickers").EnumerateArray().Select(t => t.GetString()!).ToList();
            RequestSizes.Add(tickers.Count);
            if (RequestSizes.Count == FailOnRequest)
                return new(HttpStatusCode.BadRequest) { Content = new StringContent("too many tickers") };
            return new(HttpStatusCode.OK)
            {
                Content = JsonContent.Create(new
                {
                    predictions = tickers.Select(t => new
                    {
                        ticker = t, category = "SwingTrade", xgboost_score = 60.0, ensemble_score = 61.0,
                        confidence = 0.6, optimal_threshold = 50.0, top_features = Array.Empty<object>(),
                    }),
                    total_tickers = tickers.Count,
                    categories_scored = new[] { "SwingTrade" },
                }),
            };
        }
    }

    private static MLServiceClient Client(FakeMlService service) => new(
        new HttpClient(service) { BaseAddress = new Uri("http://ml") }, NullLogger<MLServiceClient>.Instance);

    private static readonly List<string> Tickers = Enumerable.Range(0, 475).Select(i => $"T{i}").ToList();

    [Fact]
    public async Task WholeMarketIsScoredInSeveralRequests()
    {
        var service = new FakeMlService();
        var result = await Client(service).PredictAsync(Tickers, new() { ReportCategory.SwingTrade });

        Assert.Equal(Tickers, result.Predictions.Select(p => p.Ticker));
        Assert.Equal(new[] { 200, 200, 75 }, service.RequestSizes);
        Assert.Equal(475, result.TotalTickers);
    }

    [Fact]
    public async Task OneFailedRequestFailsTheCallWithTheReason()
    {
        var ex = await Assert.ThrowsAsync<HttpRequestException>(() =>
            Client(new FakeMlService { FailOnRequest = 2 }).PredictAsync(Tickers, new() { ReportCategory.SwingTrade }));
        Assert.Contains("too many tickers", ex.Message);
    }

    private sealed class Reply(string json) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, System.Text.Encoding.UTF8, "application/json") });
    }

    [Fact]
    public async Task ReadsTheMonitorReply()
    {
        // Shape of GET /api/ml/monitor
        var http = new HttpClient(new Reply("""
            {"status":"healthy","models_loaded":{"xgboost_models":["DayTrade"],"lstm_models":[],"has_ensemble_weights":true,
             "has_normalizer":true,"trained_at":null,"training_summary":null},
             "prediction_stats":{"DayTrade":{"count":0}},"drift_alerts":[],"last_trained":null}
            """)) { BaseAddress = new Uri("http://ml") };
        var monitor = await new MLServiceClient(http, NullLogger<MLServiceClient>.Instance).GetMonitoringStatusAsync();
        Assert.Equal(new[] { "DayTrade" }, monitor.ModelsLoaded.XgboostModels);
        Assert.Empty(monitor.ModelsLoaded.LstmModels);
    }

    /// <summary>Answers interface calls by method name; other calls return a completed default.</summary>
    public class Stub : DispatchProxy
    {
        public Dictionary<string, Func<object?[], object>> Answers { get; } = new();

        protected override object? Invoke(MethodInfo? method, object?[]? args) =>
            Answers.TryGetValue(method!.Name, out var answer)
                ? answer(args!)
                : throw new NotSupportedException(method.Name);

        public static T Of<T>(params (string method, Func<object?[], object> answer)[] answers) where T : class
        {
            var proxy = Create<T, Stub>();
            foreach (var (method, answer) in answers) ((Stub)(object)proxy).Answers[method] = answer;
            return proxy;
        }
    }

    private static async Task<List<ScanReport>> Generate(IMLServiceClient ml)
    {
        // Both stocks score above neutral by the formula (strong bullish pattern)
        var stocks = new[] { "OLD", "NEW" }.Select((t, i) => new Stock { Id = i + 1, Ticker = t, IsActive = true }).ToList();
        var today = DateOnly.FromDateTime(DateTime.UtcNow);
        var service = new ReportGenerationService(
            Stub.Of<IStockRepository>(("GetAllAsync", _ => Task.FromResult(stocks))),
            Stub.Of<IPriceHistoryRepository>(("GetLatestForStocksAsync", _ => Task.FromResult(
                stocks.ToDictionary(s => s.Id, s => new PriceHistory { StockId = s.Id, Date = today, Close = 10 })))),
            Stub.Of<ITechnicalSignalRepository>(("GetRecentForStocksAsync", _ => Task.FromResult(
                stocks.ToDictionary(s => s.Id, s => new List<TechnicalSignal>
                {
                    new() { StockId = s.Id, PatternType = PatternType.BullFlag, Direction = SignalDirection.Bullish, Confidence = 90, DetectedDate = today, EndDate = today, Status = "confirmed" },
                })))),
            Stub.Of<IFundamentalRepository>(("GetLatestForStocksAsync", _ => Task.FromResult(new Dictionary<int, FundamentalSnapshot>()))),
            Stub.Of<ISentimentRepository>(("GetLatestForStocksAsync", _ => Task.FromResult(new Dictionary<int, List<SentimentScore>>()))),
            Stub.Of<IScanReportRepository>(("AddAsync", a => Task.FromResult((ScanReport)a[0]!))),
            NullLogger<ReportGenerationService>.Instance, ml);

        return await service.GenerateReportsAsync(new UserScanConfig
        {
            UseMlScoring = true,
            EnabledCategories = new[] { ReportCategory.DayTrade },
        }, today);
    }

    [Fact]
    public async Task StocksTheModelsCannotScoreAreNotMixedInByFormula()
    {
        var prediction = new MLStockPredictionDto("OLD", "DayTrade", 60, 62, 61, null, 0.6, 50, new());
        var reports = await Generate(Stub.Of<IMLServiceClient>(
            ("HealthCheckAsync", _ => Task.FromResult(true)),
            ("PredictAsync", _ => Task.FromResult(new MLPredictResponseDto(new() { prediction }, 2, new() { "DayTrade" }, null)))));

        var entry = Assert.Single(Assert.Single(reports).Entries);
        Assert.Equal(1, entry.StockId);
        Assert.Equal("ml_ensemble", entry.ScoringMethod);
    }

    [Fact]
    public async Task FormulaRanksTheWholeReportWhenMlFails()
    {
        var reports = await Generate(Stub.Of<IMLServiceClient>(("HealthCheckAsync", _ => Task.FromResult(false))));

        var entries = Assert.Single(reports).Entries;
        Assert.Equal(2, entries.Count);
        Assert.All(entries, e => Assert.Equal("legacy_weighted", e.ScoringMethod));
    }
}
