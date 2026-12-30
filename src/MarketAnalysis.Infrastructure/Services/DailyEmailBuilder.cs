using System.Globalization;
using System.Net;
using System.Text;
using MarketAnalysis.Core.DTOs;

namespace MarketAnalysis.Infrastructure.Services;

/// <summary>One watchlist stock. Change is null when there is no price for the day.</summary>
public record EmailStock(
    string Ticker, string Name, decimal? Price, double? ChangePct, bool BigMove, MoveReasonDto? Reason, List<string> ChartNotes);

/// <summary>Turns the day's results into the email. Everything from outside is encoded before it goes into the HTML.</summary>
public static class DailyEmailBuilder
{
    private static readonly CultureInfo Us = CultureInfo.GetCultureInfo("en-US");
    private const string Footer = "Chart levels are places to watch, not advice: in the 2024-2026 test, breakouts did no better than the average stock.";

    public static EmailContent Build(string listName, DateOnly day, bool stillOpen, double marketChangePct, IReadOnlyList<EmailStock> stocks, int notShown)
    {
        var ordered = stocks.OrderByDescending(s => s.BigMove).ThenByDescending(s => Math.Abs(s.ChangePct ?? 0)).ToList();
        var movers = ordered.Where(s => s.BigMove).Take(3).Select(s => $"{s.Ticker} {Percent(s.ChangePct!.Value)}").ToList();
        var date = day.ToString("ddd MMM d", Us);
        var when = stillOpen ? $"{date}, market still open" : date;
        var subject = $"{date}: {(movers.Count > 0 ? string.Join(", ", movers) : "quiet day on your watchlist")}";

        var html = new StringBuilder("<div style=\"font-family:Arial,sans-serif;font-size:15px;line-height:1.45;color:#222;max-width:600px\">");
        var text = new StringBuilder();
        html.Append($"<p style=\"margin:0 0 16px\"><b>{Encode(listName)}</b>, {when}<br>S&amp;P 500 {Colored(marketChangePct)}</p>");
        text.AppendLine($"{listName}, {when}").AppendLine($"S&P 500 {Percent(marketChangePct)}").AppendLine();

        foreach (var stock in ordered)
        {
            html.Append("<div style=\"margin:0 0 16px;padding:0 0 0 10px;border-left:3px solid #ddd\">");
            var name = stock.Name == stock.Ticker ? "" : stock.Name;
            if (stock.ChangePct is { } change)
            {
                html.Append($"<b>{Encode(stock.Ticker)}</b> {Encode(name)}<br>{Money(stock.Price!.Value)} {Colored(change)}");
                text.AppendLine($"{stock.Ticker} {name}".TrimEnd()).AppendLine($"  {Money(stock.Price!.Value)} {Percent(change)}");
            }
            else
            {
                html.Append($"<b>{Encode(stock.Ticker)}</b> {Encode(name)}<br>No price for this day.");
                text.AppendLine($"{stock.Ticker} {name}".TrimEnd()).AppendLine("  No price for this day.");
            }

            if (stock.BigMove) AppendReason(html, text, stock.Reason);
            foreach (var note in stock.ChartNotes)
            {
                html.Append($"<br><span style=\"color:#555\">{Encode(note)}</span>");
                text.AppendLine($"  {note}");
            }
            html.Append("</div>");
            text.AppendLine();
        }

        if (notShown > 0)
        {
            var more = $"{notShown} more on this list not shown.";
            html.Append($"<p>{more}</p>");
            text.AppendLine(more);
        }
        if (stocks.Any(s => s.ChartNotes.Count > 0))
        {
            html.Append($"<p style=\"color:#777;font-size:13px\">{Footer}</p>");
            text.AppendLine(Footer);
        }
        return new EmailContent(subject, html.Append("</div>").ToString(), text.ToString());
    }

    private static void AppendReason(StringBuilder html, StringBuilder text, MoveReasonDto? result)
    {
        if (result is { Reason: { } reason, Headline: { } headline })
        {
            html.Append($"<br>{Encode(reason)} {Link(headline)}");
            text.AppendLine($"  {reason}").AppendLine($"  {headline.Title} {headline.Url}".TrimEnd());
            return;
        }

        var showHeadlines = result is { AiAnswered: false, Headlines.Count: > 0 };
        var line = result switch
        {
            null => "Could not check the news.",
            { AiAnswered: true } => "No clear reason found in the news.",
            _ when showHeadlines => "Could not sort the news today. The latest headlines:",
            _ => "No recent headlines found.",
        };
        html.Append($"<br>{line}");
        text.AppendLine($"  {line}");
        if (!showHeadlines) return;
        foreach (var item in result!.Headlines)
        {
            html.Append($"<br>&bull; {Link(item)}");
            text.AppendLine($"  - {item.Title} {item.Url}".TrimEnd());
        }
    }

    private static string Link(HeadlineDto headline)
    {
        var web = Uri.TryCreate(headline.Url, UriKind.Absolute, out var uri) && (uri.Scheme == Uri.UriSchemeHttps || uri.Scheme == Uri.UriSchemeHttp);
        return web ? $"<a href=\"{Encode(headline.Url!)}\">{Encode(headline.Title)}</a>" : Encode(headline.Title);
    }

    private static string Colored(double change) =>
        $"<b style=\"color:{(change >= 0 ? "#18794e" : "#c62828")}\">{Percent(change)}</b>";

    private static string Percent(double change) => change.ToString("+0.0;-0.0;0.0", Us) + "%";

    private static string Money(decimal value) => value.ToString("C2", Us);

    private static string Encode(string value) => WebUtility.HtmlEncode(value);
}
