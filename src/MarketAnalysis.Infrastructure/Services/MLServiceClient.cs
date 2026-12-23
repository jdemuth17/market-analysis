using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;
using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Interfaces;
using Microsoft.Extensions.Logging;

namespace MarketAnalysis.Infrastructure.Services;

public class MLServiceClient : IMLServiceClient
{
    /// <summary>Tickers per request: the service accepts up to 500, and smaller requests stay well inside the timeout.</summary>
    internal const int PredictBatchSize = 200;

    private readonly HttpClient _http;
    private readonly ILogger<MLServiceClient> _logger;
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        PropertyNameCaseInsensitive = true,
    };

    public MLServiceClient(HttpClient http, ILogger<MLServiceClient> logger)
    {
        _http = http;
        _logger = logger;
    }

    public async Task<MLPredictResponseDto> PredictAsync(
        List<string> tickers, List<ReportCategory> categories, bool includeShap = true)
    {
        _logger.LogInformation("ML predict: {Count} tickers, {Categories}", tickers.Count, string.Join(",", categories));

        // A stock's score doesn't depend on which others are in the request, so batches can be joined.
        // If one batch fails the whole call fails: half-scored reports would be misleading.
        var batches = new List<MLPredictResponseDto>();
        foreach (var batch in tickers.Distinct().Chunk(PredictBatchSize))
        {
            var payload = new
            {
                tickers = batch,
                categories = categories.Select(c => c.ToString()).ToList(),
                include_shap = includeShap,
            };

            var resp = await _http.PostAsJsonAsync("/api/ml/predict", payload, JsonOpts);
            if (!resp.IsSuccessStatusCode)
                throw new HttpRequestException(
                    $"ML service returned {(int)resp.StatusCode}: {await resp.Content.ReadAsStringAsync()}", null, resp.StatusCode);
            batches.Add((await resp.Content.ReadFromJsonAsync<MLPredictResponseDto>(JsonOpts))!);
        }

        return new MLPredictResponseDto(
            batches.SelectMany(b => b.Predictions).ToList(),
            batches.Sum(b => b.TotalTickers),
            categories.Select(c => c.ToString()).ToList(),
            batches.LastOrDefault()?.ModelVersion);
    }

    public async Task<MLPerformanceResponseDto> GetPerformanceAsync()
    {
        var resp = await _http.GetAsync("/api/ml/performance");
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadFromJsonAsync<MLPerformanceResponseDto>(JsonOpts))!;
    }

    public async Task<MLMonitorResponseDto> GetMonitoringStatusAsync()
    {
        var resp = await _http.GetAsync("/api/ml/monitor");
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadFromJsonAsync<MLMonitorResponseDto>(JsonOpts))!;
    }

    public async Task<bool> HealthCheckAsync()
    {
        try
        {
            var resp = await _http.GetAsync("/api/ml/health");
            return resp.IsSuccessStatusCode;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "ML service health check failed");
            return false;
        }
    }
}
