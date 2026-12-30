using System.Net;
using System.Net.Mail;
using System.Net.Mime;
using System.Text;
using Microsoft.Extensions.Options;

namespace MarketAnalysis.Infrastructure.Services;

/// <summary>The "DailyEmail" settings. Username, Password and To belong in user secrets, never in appsettings.json.</summary>
public class DailyEmailOptions
{
    /// <summary>Name of the watchlist to report on; the first one when empty.</summary>
    public string WatchList { get; set; } = "";

    /// <summary>Smaller moves get one line and no search for a reason.</summary>
    public double MinMovePercent { get; set; } = 1.5;

    public string SmtpHost { get; set; } = "";
    public int SmtpPort { get; set; } = 587;
    public bool UseTls { get; set; } = true;
    public string Username { get; set; } = "";
    public string Password { get; set; } = "";
    public string To { get; set; } = "";
}

public record EmailContent(string Subject, string Html, string Text);

public interface IEmailSender
{
    Task SendAsync(EmailContent email, CancellationToken cancellationToken);
}

public class SmtpEmailSender : IEmailSender
{
    private readonly DailyEmailOptions _options;

    public SmtpEmailSender(IOptions<DailyEmailOptions> options) => _options = options.Value;

    public async Task SendAsync(EmailContent email, CancellationToken cancellationToken)
    {
        using var message = new MailMessage(_options.Username, _options.To)
        {
            Subject = email.Subject,
            SubjectEncoding = Encoding.UTF8,
            Body = email.Text,
            BodyEncoding = Encoding.UTF8,
        };
        message.AlternateViews.Add(AlternateView.CreateAlternateViewFromString(email.Html, Encoding.UTF8, MediaTypeNames.Text.Html));

        using var client = new SmtpClient(_options.SmtpHost, _options.SmtpPort)
        {
            EnableSsl = _options.UseTls,
            Credentials = new NetworkCredential(_options.Username, _options.Password),
        };
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(60));
        try
        {
            await client.SendMailAsync(message, timeout.Token);
        }
        catch (SmtpException ex) when (ex.StatusCode is SmtpStatusCode.MustIssueStartTlsFirst or SmtpStatusCode.ClientNotPermitted
            || ex.Message.Contains("authenticat", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("The mail server did not accept the login. Check the username and app password.", ex);
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            throw new TimeoutException("The mail server did not answer within a minute. Check the server name and port.", ex);
        }
    }
}
