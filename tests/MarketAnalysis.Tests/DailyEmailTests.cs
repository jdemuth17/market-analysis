using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Interfaces;
using MarketAnalysis.Core.Scoring;
using MarketAnalysis.Infrastructure.Services;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using Stub = MarketAnalysis.Tests.MlScoringTests.Stub;

namespace MarketAnalysis.Tests;

public class DailyEmailTests
{
    private static readonly DateOnly Day = new(2026, 12, 29); // a Tuesday
    private static readonly DateTimeOffset Evening = new(2026, 12, 29, 22, 30, 0, TimeSpan.Zero); // 5:30 PM Eastern

    private sealed class Clock(DateTimeOffset now) : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => now;
    }

    private sealed class Outbox : IEmailSender
    {
        public List<EmailContent> Sent { get; } = new();
        public Task SendAsync(EmailContent email, CancellationToken cancellationToken)
        {
            Sent.Add(email);
            return Task.CompletedTask;
        }
    }

    private static TickerPriceDataDto Prices(string ticker, decimal before, decimal now, DateOnly? last = null)
    {
        var day = last ?? Day;
        OHLCVBarDto Bar(DateOnly date, decimal close) => new(date, close, close, close, close, close, 1_000_000);
        return new(ticker, new() { Bar(day.AddDays(-1), before), Bar(day, now) });
    }

    private static MoveReasonDto Reason(string ticker, string? reason, bool answered = true, string? url = "https://news.example/a") =>
        new(ticker, answered, reason, reason is null ? null : new HeadlineDto("The headline", url), new() { new("Newest headline", url) });

    private readonly Outbox _outbox = new();
    private List<MoveRequestDto> _asked = new();

    private DailyEmailService Service(TickerPriceDataDto[] prices, Func<List<MoveReasonDto>>? reasons = null,
        DateTimeOffset? now = null, string password = "p", string watchList = "", int stocks = 0)
    {
        var tickers = stocks > 0 ? Enumerable.Range(0, stocks).Select(i => $"T{i}") : prices.Select(p => p.Ticker).Where(t => t != "SPY");
        var list = new WatchList
        {
            Id = 1, Name = "Mine",
            Items = tickers.Select((t, i) => new WatchListItem { Stock = new Stock { Id = i, Ticker = t, Name = t + " <Inc>" } }).ToList(),
        };
        return new DailyEmailService(
            Stub.Of<IWatchListRepository>(
                ("GetAllWithItemCountAsync", _ => Task.FromResult(new List<WatchList> { list })),
                ("GetWithItemsAsync", _ => Task.FromResult<WatchList?>(list))),
            Stub.Of<IPythonServiceClient>(
                ("FetchPricesAsync", _ => Task.FromResult(new FetchPricesResponseDto(prices.ToList(), 0, 0, 0))),
                ("ExplainMovesAsync", a =>
                {
                    _asked = (List<MoveRequestDto>)a[0]!;
                    return Task.FromResult((reasons ?? (() => new()))());
                })),
            _outbox,
            Options.Create(new DailyEmailOptions { SmtpHost = "h", Username = "u", Password = password, To = "t", WatchList = watchList }),
            NullLogger<DailyEmailService>.Instance, new Clock(now ?? Evening));
    }

    [Fact]
    public async Task OnlyBigMovesAreLookedUpAndTheyComeFirst()
    {
        var service = Service(new[] { Prices("SPY", 100, 101), Prices("CALM", 100, 101), Prices("JUMP", 100, 104.2m) },
            () => new() { Reason("JUMP", "Profit beat forecasts.") });
        await service.RunScheduledAsync();

        Assert.Equal(new MoveRequestDto("JUMP", "JUMP <Inc>", _asked[0].ChangePct, _asked[0].MarketChangePct, Day, Day.AddDays(-1)), Assert.Single(_asked));
        var email = Assert.Single(_outbox.Sent);
        Assert.Equal("Tue Dec 29: JUMP +4.2%", email.Subject);
        Assert.Contains("S&P 500 +1.0%", email.Text);
        Assert.Contains("<a href=\"https://news.example/a\">The headline</a>", email.Html);
        Assert.True(email.Text.IndexOf("JUMP", StringComparison.Ordinal) < email.Text.IndexOf("CALM", StringComparison.Ordinal));
        Assert.DoesNotContain("<Inc>", email.Html);
    }

    [Fact]
    public async Task SaysSoWhenThereIsNoReason()
    {
        var prices = new[] { Prices("SPY", 100, 100), Prices("DROP", 100, 90) };
        await Service(prices, () => new() { Reason("DROP", null) }).SendNowAsync();
        await Service(prices, () => new() { Reason("DROP", null, answered: false) }).SendNowAsync();
        await Service(prices, () => throw new HttpRequestException("down")).SendNowAsync();

        Assert.Contains("No clear reason found", _outbox.Sent[0].Text);
        Assert.DoesNotContain("Newest headline", _outbox.Sent[0].Text);
        Assert.Contains("Newest headline", _outbox.Sent[1].Text);
        Assert.Contains("Could not check the news", _outbox.Sent[2].Text);
    }

    [Fact]
    public async Task ScheduledRunSkipsHolidaysMorningsAndMissingSetup()
    {
        var prices = new[] { Prices("SPY", 100, 101), Prices("A", 100, 101) };
        await Service(prices, now: Evening.AddDays(1)).RunScheduledAsync();
        await Service(prices, now: Evening.AddHours(-8)).RunScheduledAsync();
        await Service(prices, password: "").RunScheduledAsync();
        Assert.Empty(_outbox.Sent);

        Assert.True((await Service(prices, now: Evening.AddDays(1)).SendNowAsync()).Sent);
    }

    [Fact]
    public async Task NoMarketPricesIsAnErrorSoTheJobIsRetried()
    {
        var service = Service(new[] { new TickerPriceDataDto("SPY", new(), "down"), Prices("A", 100, 101) });
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.RunScheduledAsync());
        Assert.Empty(_outbox.Sent);
    }

    [Fact]
    public async Task OldPricesAreNotPassedOffAsTodays()
    {
        await Service(new[] { Prices("SPY", 100, 101), Prices("HALT", 100, 150, Day.AddDays(-1)) }).SendNowAsync();
        Assert.Contains("No price for this day", _outbox.Sent[0].Text);
        Assert.Contains("quiet day", _outbox.Sent[0].Subject);
    }

    [Fact]
    public async Task AMoveShownAsTheLimitCountsAndMiddayIsLabelled()
    {
        var prices = new[] { Prices("SPY", 100, 100), Prices("EDGE", 100, 98.52m) };
        await Service(prices, () => new() { Reason("EDGE", null) }, now: Evening.AddHours(-5)).SendNowAsync();
        await Service(prices).SendNowAsync();
        Assert.Single(_asked);
        Assert.Contains("market still open", _outbox.Sent[0].Text);
        Assert.DoesNotContain("market still open", _outbox.Sent[1].Text);
    }

    [Fact]
    public async Task LongListsAreCutAndTheEmailSaysSo()
    {
        await Service(new[] { Prices("SPY", 100, 101) }, stocks: 12).SendNowAsync();
        Assert.Contains("2 more on this list not shown", _outbox.Sent[0].Text);
    }

    [Fact]
    public async Task AWrongListNameIsReported()
    {
        var result = await Service(new[] { Prices("SPY", 100, 101) }, watchList: "Typo").SendNowAsync();
        Assert.False(result.Sent);
        Assert.Contains("Typo", result.Message);
    }

    [Fact]
    public async Task ScriptLinksAreNotClickable()
    {
        await Service(new[] { Prices("SPY", 100, 100), Prices("DROP", 100, 90) },
            () => new() { Reason("DROP", "Bad quarter.", url: "javascript:alert(1)") }).SendNowAsync();
        Assert.DoesNotContain("href", _outbox.Sent[0].Html);
    }

    private static DetectedPatternDto Pattern(string type, string direction, string status, double breakout, double fail, int daysAgo = 0) =>
        new(type, direction, 70, Day.AddDays(-30), Day.AddDays(-daysAgo), new() { ["breakout"] = breakout, ["fail"] = fail }, status);

    [Fact]
    public void ChartNotesTellTodaysNewsOrTheNearestLevels()
    {
        Assert.Equal("Broke out of a bull flag today, above $89.40.", Assert.Single(ChartNotes.For(new[]
        {
            Pattern("bull_flag", "bullish", "confirmed", 89.4, 84.1), Pattern("cup_and_handle", "bullish", "forming", 91, 80),
            Pattern("double_top", "bearish", "failed", 70, 88, daysAgo: 3),
        }, Day, 90)));
        Assert.Equal("Watch: cup and handle. Breaks out above $91.00, fails below $80.00.", Assert.Single(ChartNotes.For(new[]
        {
            Pattern("double_top", "bearish", "forming", 70, 99), Pattern("cup_and_handle", "bullish", "forming", 91, 80),
        }, Day, 90)));
        Assert.StartsWith("Caution: head and shoulders", Assert.Single(ChartNotes.For(new[]
        {
            Pattern("head_and_shoulders", "bearish", "forming", 70, 99), Pattern("cup_and_handle", "bullish", "forming", 91, 80),
        }, Day, 90)));
        Assert.Equal("A double top failed today, closing above $88.00.",
            Assert.Single(ChartNotes.For(new[] { Pattern("double_top", "bearish", "failed", 70, 88) }, Day, 90)));
        Assert.Empty(ChartNotes.For(Array.Empty<DetectedPatternDto>(), Day, 90));
    }
}
