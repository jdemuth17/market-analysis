using System.Net;
using System.Text;
using System.Text.Json;
using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Scoring;
using MarketAnalysis.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;

namespace MarketAnalysis.Tests;

public class FormulaScoringTests
{
    private static readonly DateOnly Today = new(2026, 12, 22);

    // Confidence is on the detector's 0-100 scale
    private static TechnicalSignal Signal(
        SignalDirection direction, double confidence, PatternType type = PatternType.DoubleBottom,
        string status = "forming", int detectedDaysAgo = 0, int endedDaysAgo = 0) => new()
    {
        PatternType = type, Direction = direction, Confidence = confidence, Status = status,
        DetectedDate = Today.AddDays(-detectedDaysAgo), EndDate = Today.AddDays(-endedDaysAgo),
    };

    private static double Technical(ReportCategory category, params TechnicalSignal[] signals) =>
        TechnicalScorer.Score(category, signals, Today).Score;

    public static IEnumerable<object[]> Categories => Enum.GetValues<ReportCategory>().Select(c => new object[] { c });

    [Theory, MemberData(nameof(Categories))]
    public void BearishScoresBelowNeutral_BullishAbove_AndStrengthMatters(ReportCategory category)
    {
        var strongBear = Technical(category, Signal(SignalDirection.Bearish, 95));
        var weakBear = Technical(category, Signal(SignalDirection.Bearish, 45));
        var none = Technical(category);
        var weakBull = Technical(category, Signal(SignalDirection.Bullish, 45));
        var strongBull = Technical(category, Signal(SignalDirection.Bullish, 95));

        Assert.Equal(50, none);
        Assert.True(0 < strongBear && strongBear < weakBear && weakBear < none
            && none < weakBull && weakBull < strongBull && strongBull < 100);
    }

    [Fact]
    public void OpposingPatternsCancelOut()
    {
        Assert.Equal(50, Technical(ReportCategory.DayTrade,
            Signal(SignalDirection.Bullish, 80), Signal(SignalDirection.Bearish, 80, PatternType.DoubleTop)), 6);
    }

    [Fact]
    public void ScanningEveryDayDoesNotInflateTheScore()
    {
        var once = Technical(ReportCategory.SwingTrade, Signal(SignalDirection.Bullish, 80));
        var fiveDays = Technical(ReportCategory.SwingTrade,
            Enumerable.Range(0, 5).Select(d => Signal(SignalDirection.Bullish, 80, detectedDaysAgo: d)).ToArray());
        Assert.Equal(once, fiveDays);
    }

    [Fact]
    public void OldFailedAndStalePatternsAreIgnored()
    {
        Assert.Equal(50, Technical(ReportCategory.DayTrade, Signal(SignalDirection.Bullish, 90, endedDaysAgo: 60)));
        Assert.Equal(50, Technical(ReportCategory.DayTrade, Signal(SignalDirection.Bullish, 90, status: "failed")));
        Assert.Equal(50, Technical(ReportCategory.DayTrade, Signal(SignalDirection.Bullish, 90, detectedDaysAgo: 10)));
    }

    [Fact]
    public void SwingPrefersFormingPatterns_HoldsPreferConfirmed()
    {
        var forming = Signal(SignalDirection.Bullish, 80);
        var confirmed = Signal(SignalDirection.Bullish, 80, status: "confirmed");
        Assert.True(Technical(ReportCategory.SwingTrade, forming) > Technical(ReportCategory.SwingTrade, confirmed));
        Assert.True(Technical(ReportCategory.ShortTermHold, confirmed) > Technical(ReportCategory.ShortTermHold, forming));
    }

    [Fact]
    public void ShownPatternAgreesWithTheScore()
    {
        var (score, top) = TechnicalScorer.Score(ReportCategory.DayTrade, new[]
        {
            Signal(SignalDirection.Bearish, 90, PatternType.DoubleTop),
            Signal(SignalDirection.Bullish, 70, PatternType.BullFlag),
            Signal(SignalDirection.Bullish, 60, PatternType.CupAndHandle),
        }, Today);
        Assert.True(score > 50);
        Assert.Equal(PatternType.BullFlag, top!.PatternType);
    }

    [Fact]
    public void PatternsWithoutATrackRecordOnlyNudgeTheScore()
    {
        const ReportCategory c = ReportCategory.SwingTrade;
        Assert.InRange(Technical(c, Signal(SignalDirection.Bullish, 100, PatternType.CupAndHandle)), 50.1, 60);
        Assert.True(Technical(c, Signal(SignalDirection.Bearish, 80, PatternType.HeadAndShoulders)) < 35);
        Assert.Equal(50, Technical(c, Signal(SignalDirection.Bearish, 90, PatternType.BearFlag, "confirmed")));
    }

    [Fact]
    public void AiGetsOnlyTheLivePatternsWithTheirLevels()
    {
        var live = Signal(SignalDirection.Bullish, 70, PatternType.BullFlag);
        live.KeyPriceLevels = "{\"breakout\":89.4,\"fail\":84.1}";
        var pattern = Assert.Single(AiPredictionMapper.DescribePatterns(new[]
        {
            live, Signal(SignalDirection.Bullish, 90, status: "failed"),
            Signal(SignalDirection.Bullish, 90, PatternType.CupAndHandle, detectedDaysAgo: 3),
        }, Today));
        Assert.Equal(("BullFlag", "bullish", "forming", 89.4),
            (pattern.PatternType, pattern.Direction, pattern.Status, pattern.KeyLevels["breakout"]));
    }

    [Fact]
    public void DayTradesAreOffByDefault() =>
        Assert.DoesNotContain(ReportCategory.DayTrade, new UserScanConfig().EnabledCategories);

    private static FundamentalSnapshot Company(double score) => new()
    {
        CompositeScore = score, ValueScore = score, QualityScore = score, GrowthScore = score, SafetyScore = score,
    };

    private static List<SentimentScore> Mood(double positive, double negative, int daysAgo = 0) => new()
    {
        new SentimentScore { Source = SentimentSource.News, PositiveScore = positive, NegativeScore = negative,
            SampleSize = 20, AnalysisDate = Today.AddDays(-daysAgo) },
    };

    private static double Composite(ReportCategory category, FundamentalSnapshot? company,
        List<TechnicalSignal> signals, List<SentimentScore> mood, UserScanConfig? config = null) =>
        ReportGenerationService.ScoreForCategory(category, company, signals, mood, config ?? new(), Today).composite;

    [Theory, MemberData(nameof(Categories))]
    public void StockWithNothingInItsFavourIsNotAPick(ReportCategory category)
    {
        Assert.True(Composite(category, Company(50), new(), new()) <= ReportGenerationService.NeutralComposite);
        Assert.True(Composite(category, null, new(), new()) <= ReportGenerationService.NeutralComposite);
        Assert.True(Composite(category, Company(50), new() { Signal(SignalDirection.Bearish, 80) }, new())
            < ReportGenerationService.NeutralComposite);
    }

    [Fact]
    public void EachFactorMovesTheResult()
    {
        const ReportCategory c = ReportCategory.ShortTermHold;
        var baseline = Composite(c, Company(50), new(), new());
        Assert.True(Composite(c, Company(80), new(), new()) > baseline);
        Assert.True(Composite(c, Company(50), new() { Signal(SignalDirection.Bullish, 80) }, new()) > baseline);
        Assert.True(Composite(c, Company(50), new(), Mood(0.6, 0.1)) > baseline);
        Assert.Equal(baseline, Composite(c, Company(50), new(), Mood(0.6, 0.1, daysAgo: 30))); // stale mood
    }

    [Fact]
    public void WeightsThatDoNotAddUpStillGiveA0To100Score()
    {
        var config = new UserScanConfig { TechnicalWeight = 1, FundamentalWeight = 1, SentimentWeight = 1 };
        Assert.Equal(50, Composite(ReportCategory.DayTrade, null, new(), new(), config));
    }

    private sealed class CapturingHandler : HttpMessageHandler
    {
        public string Body = "";
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            Body = await request.Content!.ReadAsStringAsync(ct);
            return new HttpResponseMessage(HttpStatusCode.OK)
                { Content = new StringContent("{\"scores\":[]}", Encoding.UTF8, "application/json") };
        }
    }

    [Fact]
    public async Task GrowthRatesAreSentAsGrowth_NotDollarsPerShare()
    {
        var handler = new CapturingHandler();
        var client = new PythonServiceClient(
            new HttpClient(handler) { BaseAddress = new Uri("http://test") }, NullLogger<PythonServiceClient>.Instance);

        await client.ScoreFundamentalsBatchAsync(new()
        {
            new FundamentalDataDto("X", PriceToBook: 3, RevenuePerShare: 25, EarningsPerShare: 6.5,
                RevenueGrowth: -0.05, EarningsGrowth: 0.1),
        });

        var item = JsonDocument.Parse(handler.Body).RootElement.GetProperty("items")[0];
        Assert.Equal(-0.05, item.GetProperty("revenue_growth").GetDouble());
        Assert.Equal(0.1, item.GetProperty("earnings_growth").GetDouble());
        Assert.Equal(6.5, item.GetProperty("earnings_per_share").GetDouble());
        Assert.Equal(3, item.GetProperty("price_to_book").GetDouble());
    }
}
