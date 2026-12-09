using System.Text.Json;
using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Scoring;
using MarketAnalysis.Infrastructure.Services;

namespace MarketAnalysis.Tests;

public class MlReportEntryTests
{
    private static readonly Stock Stock = new() { Id = 7, Ticker = "ABC" };
    private static readonly PriceHistory Price = new() { StockId = 7, Date = new DateOnly(2026, 12, 8), Close = 42.5m };

    private static MLStockPredictionDto Prediction(double ensemble, double xgbProbability) => new(
        "ABC", "SwingTrade",
        XgboostScore: xgbProbability * 100, LstmScore: 40.0, EnsembleScore: ensemble,
        PredictedReturnPct: null, Confidence: xgbProbability, OptimalThreshold: 36,
        TopFeatures: new()
        {
            new MLFeatureImpactDto("rsi_14", Impact: 0.31, Value: 1.2),
            new MLFeatureImpactDto("volume_ratio", Impact: -0.12, Value: -0.4),
        });

    private static readonly FormulaScores Formula = new(55, 62, 48, 51, "BullFlag", "Bullish", new());

    [Fact]
    public void LowRawProbability_IsNotLabelledBearish()
    {
        // Raw XGBoost output 0.3 used to be shown as "Bearish".
        var entry = ReportGenerationService.CreateMlEntry(
            ReportCategory.SwingTrade, Stock, Price, Prediction(45, 0.30), 36, Formula with { direction = null, topPattern = null });

        Assert.Null(entry.Direction);
        Assert.Null(entry.PatternDetected);
    }

    [Fact]
    public void ComponentColumnsHoldFormulaScoresNotModelOutputs()
    {
        var entry = ReportGenerationService.CreateMlEntry(
            ReportCategory.SwingTrade, Stock, Price, Prediction(45, 0.30), 36, Formula);

        Assert.Equal(45, entry.CompositeScore);          // ML ensemble ranks the pick
        Assert.Equal(62, entry.TechnicalScore);
        Assert.Equal(48, entry.FundamentalScore);
        Assert.Equal(51, entry.SentimentScore);
        Assert.Equal("BullFlag", entry.PatternDetected); // a chart pattern, not an ML feature name
        Assert.Equal("Bullish", entry.Direction);        // that pattern's direction
        Assert.Equal("ml_ensemble", entry.ScoringMethod);
        Assert.Equal(42.5m, entry.CurrentPrice);
    }

    [Fact]
    public void ReasoningExplainsTargetAndDrivers()
    {
        var entry = ReportGenerationService.CreateMlEntry(
            ReportCategory.SwingTrade, Stock, Price, Prediction(45, 0.30), 36, Formula);

        var json = JsonDocument.Parse(entry.Reasoning).RootElement;
        Assert.Equal("ml_ensemble", json.GetProperty("scoringMethod").GetString());
        Assert.Equal(45, json.GetProperty("mlScore").GetDouble());
        Assert.Equal(36, json.GetProperty("mlThreshold").GetDouble());
        Assert.Equal("a rise of more than 5% within 5 trading days", json.GetProperty("mlTarget").GetString());
        Assert.Equal(62, json.GetProperty("technicalScore").GetDouble());
        Assert.False(json.TryGetProperty("modelConfidence", out _));

        var drivers = json.GetProperty("topDrivers").EnumerateArray().Select(d => d.GetString()).ToList();
        Assert.Equal("rsi_14 raised the score (SHAP +0.31, normalized value 1.20)", drivers[0]);
        Assert.Equal("volume_ratio lowered the score (SHAP -0.12, normalized value -0.40)", drivers[1]);
    }

    [Theory]
    [InlineData(ReportCategory.DayTrade, "a rise of more than 2% within 1 trading day")]
    [InlineData(ReportCategory.LongTermHold, "a rise of more than 15% within 30 trading days")]
    public void MlTarget_DescribesTrainingLabel(ReportCategory category, string expected) =>
        Assert.Equal(expected, MlTarget.Describe(category));
}

public class MlTargetSyncTests
{
    [Fact]
    public void MatchesPythonLabelConfig()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "MarketAnalysis.sln"))) dir = dir.Parent;
        Assert.NotNull(dir);
        var source = File.ReadAllText(Path.Combine(dir!.FullName,
            "src", "MarketAnalysis.MLService", "app", "backfill", "label_generator.py"));

        foreach (var category in Enum.GetValues<ReportCategory>())
        {
            var (gain, days) = MlTarget.For(category);
            var key = category.ToString().ToLowerInvariant();
            var match = System.Text.RegularExpressions.Regex.Match(source,
                $"\"{key}\":\\s*{{\"horizon\":\\s*(\\d+),\\s*\"threshold\":\\s*([0-9.]+)}}");
            Assert.True(match.Success, $"LABEL_CONFIG entry for {key} not found");
            Assert.Equal(days, int.Parse(match.Groups[1].Value));
            Assert.Equal(gain, double.Parse(match.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture), 6);
        }
    }
}
