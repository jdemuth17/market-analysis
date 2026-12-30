# Daily watchlist email

Weekdays at 5:30 PM Eastern the web app emails how your watchlist did: price, move, the S&P 500's move, the
headline that explains a move of 1.5% or more (or that none was found), and chart levels to watch.

The web app and the Python data service both have to be running at that time. Days without trading are skipped.
Set the Ollama key (`MA_OLLAMA_API_KEY`) to get reasons; without it the email lists the latest headlines instead.

## Set it up

1. Make a watchlist on the Watchlists page. The email covers up to 10 stocks.
2. Create an app password for your email account (Gmail: Google Account, Security, App passwords; it needs
   2-Step Verification). Your normal password will not work.
3. Save your details on your own computer. Run these from `src/MarketAnalysis.Web`:

   ```bash
   dotnet user-secrets set "DailyEmail:Username" "you@gmail.com"
   dotnet user-secrets set "DailyEmail:To" "you@gmail.com"
   dotnet user-secrets set "DailyEmail:Password" "your app password"
   ```

   They are stored outside the repository. Never put them in `appsettings.json`: this repository is public.
4. Restart the web app and press **Send me one now** on the Watchlists page.

User secrets are read when the app runs in Development, which `dotnet run` and Visual Studio do. Anywhere else, set
environment variables such as `DailyEmail__Password`.

## Other settings (`DailyEmail` in `appsettings.json`)

| Setting | Meaning |
|---|---|
| `WatchList` | Name of the watchlist to use. Empty means the first one. |
| `MinMovePercent` | Smaller moves get no search for a reason. Default 1.5. |
| `SmtpHost`, `SmtpPort` | Your mail provider's server. Default Gmail. |

If no email arrives, look for `daily-watchlist-email` under Recurring Jobs at `/hangfire`.
