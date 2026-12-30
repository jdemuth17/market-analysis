using Hangfire;
using MarketAnalysis.Core.DTOs;
using MarketAnalysis.Core.Entities;
using MarketAnalysis.Core.Enums;
using MarketAnalysis.Core.Interfaces;
using MarketAnalysis.Core.Scoring;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace MarketAnalysis.Infrastructure.Services;

/// <summary>Fetches its own prices and news, so it does not depend on the evening scan.</summary>
public class DailyEmailService : IDailyEmailService
{
    public const int MaxStocks = 10;
    private const int CloseHour = 16;
    private const string Market = "SPY";
    private const int MinBarsForPatterns = 30;
    private static readonly TimeZoneInfo Eastern = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");

    private readonly IWatchListRepository _watchLists;
    private readonly IPythonServiceClient _python;
    private readonly IEmailSender _sender;
    private readonly DailyEmailOptions _options;
    private readonly TimeProvider _clock;
    private readonly ILogger<DailyEmailService> _logger;

    public DailyEmailService(IWatchListRepository watchLists, IPythonServiceClient python, IEmailSender sender,
        IOptions<DailyEmailOptions> options, ILogger<DailyEmailService> logger, TimeProvider? clock = null)
    {
        _watchLists = watchLists;
        _python = python;
        _sender = sender;
        _options = options.Value;
        _logger = logger;
        _clock = clock ?? TimeProvider.System;
    }

    public IReadOnlyList<string> MissingSettings => new[]
    {
        (Name: "SmtpHost", Value: _options.SmtpHost), (Name: "Username", Value: _options.Username),
        (Name: "Password", Value: _options.Password), (Name: "To", Value: _options.To),
    }.Where(s => string.IsNullOrWhiteSpace(s.Value)).Select(s => s.Name).ToList();

    [AutomaticRetry(Attempts = 3, DelaysInSeconds = new[] { 60, 300, 900 })]
    [DisableConcurrentExecution(600)]
    public async Task RunScheduledAsync(CancellationToken cancellationToken = default)
    {
        if (MissingSettings.Count > 0)
        {
            _logger.LogInformation("Daily email is not set up; missing {Settings}", string.Join(", ", MissingSettings));
            return;
        }

        // When the app was off at 5:30 PM, Hangfire runs the job as soon as it starts, maybe the next morning
        var now = EasternNow();
        if (now.Hour < CloseHour)
        {
            _logger.LogInformation("Daily email skipped: the market has not closed yet");
            return;
        }
        var result = await SendAsync(DateOnly.FromDateTime(now), cancellationToken);
        _logger.LogInformation("Daily email: {Message}", result.Message);
    }

    private DateTime EasternNow() => TimeZoneInfo.ConvertTime(_clock.GetUtcNow(), Eastern).DateTime;

    public Task<DailyEmailResult> SendNowAsync(CancellationToken cancellationToken = default) =>
        MissingSettings.Count > 0
            ? Task.FromResult(new DailyEmailResult(false, $"Email is not set up. Missing: {string.Join(", ", MissingSettings)}"))
            : SendAsync(null, cancellationToken);

    /// <param name="onlyDay">Send nothing unless this is the latest trading day.</param>
    private async Task<DailyEmailResult> SendAsync(DateOnly? onlyDay, CancellationToken cancellationToken)
    {
        var list = await FindWatchListAsync();
        if (list is null)
            return new(false, _options.WatchList == "" ? "There is no watchlist yet" : $"There is no watchlist named {_options.WatchList}");
        if (list.Items.Count == 0) return new(false, $"{list.Name} has no stocks");
        var stocks = list.Items.OrderBy(i => i.AddedAtUtc).Select(i => i.Stock).Take(MaxStocks).ToList();

        var response = await _python.FetchPricesAsync(stocks.Select(s => s.Ticker).Append(Market).Distinct().ToList(), "1y");
        var prices = response.Data.ToDictionary(d => d.Ticker, d => d.Bars.OrderBy(b => b.Date).ToList(), StringComparer.OrdinalIgnoreCase);
        // Everything is measured against the market's day, so no price means something is wrong: let the job retry
        if (!prices.TryGetValue(Market, out var market) || market.Count < 2)
            throw new InvalidOperationException("No market prices from the data service");
        var (day, previousDay) = (market[^1].Date, market[^2].Date);
        if (onlyDay is not null && day != onlyDay) return new(false, $"No trading on {onlyDay:yyyy-MM-dd}, nothing sent");
        var marketChange = Change(market);

        var found = stocks.Select(stock =>
        {
            var bars = prices.GetValueOrDefault(stock.Ticker);
            var hasDay = bars is { Count: >= 2 } && bars[^1].Date == day && bars[^2].Date == previousDay && bars[^2].Close > 0;
            return (stock, bars, change: hasDay ? Change(bars!) : (double?)null);
        }).ToList();
        bool Big(double? change) => change is { } c && Math.Round(Math.Abs(c), 1) >= _options.MinMovePercent; // as shown

        var reasons = await ExplainAsync(found.Where(f => Big(f.change))
            .Select(f => new MoveRequestDto(f.stock.Ticker, f.stock.Name, f.change!.Value, marketChange, day, previousDay)).ToList());

        var lines = new List<EmailStock>();
        foreach (var (stock, bars, change) in found)
        {
            lines.Add(new EmailStock(stock.Ticker, stock.Name, change is null ? null : bars![^1].Close, change, Big(change),
                reasons.GetValueOrDefault(stock.Ticker), change is null ? new() : await ChartNotesAsync(stock.Ticker, bars!)));
        }

        var now = EasternNow();
        var stillOpen = day == DateOnly.FromDateTime(now) && now.Hour < CloseHour;
        var email = DailyEmailBuilder.Build(list.Name, day, stillOpen, marketChange, lines, list.Items.Count - stocks.Count);
        await _sender.SendAsync(email, cancellationToken);
        return new(true, $"Sent {list.Name} for {day:MMM d}");
    }

    private async Task<WatchList?> FindWatchListAsync()
    {
        var lists = await _watchLists.GetAllWithItemCountAsync();
        var chosen = string.IsNullOrWhiteSpace(_options.WatchList)
            ? lists.MinBy(l => l.Id)
            : lists.FirstOrDefault(l => string.Equals(l.Name, _options.WatchList.Trim(), StringComparison.OrdinalIgnoreCase));
        return chosen is null ? null : await _watchLists.GetWithItemsAsync(chosen.Id);
    }

    private static double Change(List<OHLCVBarDto> bars) => (double)(bars[^1].Close / bars[^2].Close - 1) * 100;

    /// <summary>Prices are worth sending without reasons, so a failure here only leaves them out.</summary>
    private async Task<Dictionary<string, MoveReasonDto>> ExplainAsync(List<MoveRequestDto> moves)
    {
        if (moves.Count == 0) return new();
        try
        {
            return (await _python.ExplainMovesAsync(moves)).ToDictionary(r => r.Ticker);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Daily email goes out without reasons");
            return new();
        }
    }

    private async Task<List<string>> ChartNotesAsync(string ticker, List<OHLCVBarDto> bars)
    {
        if (bars.Count < MinBarsForPatterns) return new();
        try
        {
            var analysis = await _python.RunFullTechnicalAnalysisAsync(ticker, bars, new(), Enum.GetValues<PatternType>().ToList());
            return ChartNotes.For(analysis.DetectedPatterns, bars[^1].Date, bars[^1].Close);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Daily email goes out without chart levels for {Ticker}", ticker);
            return new();
        }
    }
}
