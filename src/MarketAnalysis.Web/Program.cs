using Hangfire;
using Hangfire.PostgreSql;
using MarketAnalysis.Core.Interfaces;
using MarketAnalysis.Infrastructure.Data;
using MarketAnalysis.Infrastructure.Repositories;
using MarketAnalysis.Infrastructure.Services;
using MarketAnalysis.Web.Components;
using Microsoft.EntityFrameworkCore;
using MudBlazor.Services;
using Polly;
using Polly.Extensions.Http;

var builder = WebApplication.CreateBuilder(args);
var config = builder.Configuration;

// ----- Database -----
builder.Services.AddDbContext<MarketAnalysisDbContext>(opts =>
    opts.UseNpgsql(config.GetConnectionString("DefaultConnection"),
        npgsqlOpts => npgsqlOpts.EnableRetryOnFailure(
            maxRetryCount: 3,
            maxRetryDelay: TimeSpan.FromSeconds(5),
            errorCodesToAdd: null)));

// ----- Repositories -----
builder.Services.AddScoped<IStockRepository, StockRepository>();
builder.Services.AddScoped<IPriceHistoryRepository, PriceHistoryRepository>();
builder.Services.AddScoped<ITechnicalSignalRepository, TechnicalSignalRepository>();
builder.Services.AddScoped<IFundamentalRepository, FundamentalRepository>();
builder.Services.AddScoped<ISentimentRepository, SentimentRepository>();
builder.Services.AddScoped<IScanReportRepository, ScanReportRepository>();
builder.Services.AddScoped<IWatchListRepository, WatchListRepository>();
builder.Services.AddScoped<IUserScanConfigRepository, UserScanConfigRepository>();
builder.Services.AddScoped<IIndexDefinitionRepository, IndexDefinitionRepository>();
builder.Services.AddScoped<IAiPredictionRepository, AiPredictionRepository>();

// ----- HttpClient for Blazor component self-calls -----
builder.Services.AddScoped(sp =>
{
    var nav = sp.GetRequiredService<Microsoft.AspNetCore.Components.NavigationManager>();
    return new HttpClient { BaseAddress = new Uri(nav.BaseUri) };
});

// ----- Python Service HTTP Client with Polly -----
builder.Services.AddHttpClient<IPythonServiceClient, PythonServiceClient>(client =>
{
    client.BaseAddress = new Uri(config["PythonService:BaseUrl"] ?? "http://localhost:8000");
    client.Timeout = TimeSpan.FromMinutes(10); // Single-batch sentiment call may process 30+ tickers
})
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .WaitAndRetryAsync(3, i => TimeSpan.FromSeconds(Math.Pow(2, i))))
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .CircuitBreakerAsync(5, TimeSpan.FromSeconds(30)));

// ----- ML Service HTTP Client with Polly -----
builder.Services.AddHttpClient<IMLServiceClient, MLServiceClient>(client =>
{
    client.BaseAddress = new Uri(config["MLService:BaseUrl"] ?? "http://localhost:8003");
    client.Timeout = TimeSpan.FromMinutes(2);
})
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .WaitAndRetryAsync(3, i => TimeSpan.FromSeconds(Math.Pow(2, i))))
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .CircuitBreakerAsync(5, TimeSpan.FromSeconds(30)));

// ----- Business Services -----
builder.Services.AddSingleton<IScanProgressTracker, ScanProgressTracker>();
builder.Services.AddScoped<IMarketDataIngestionService, MarketDataIngestionService>();
builder.Services.AddScoped<IReportGenerationService, ReportGenerationService>();
builder.Services.AddScoped<IDailyScanService, DailyScanService>();
builder.Services.AddScoped<IPredictionEvaluationService, PredictionEvaluationService>();
builder.Services.AddScoped<IPickOutcomeService, PickOutcomeService>();
builder.Services.Configure<DailyEmailOptions>(config.GetSection("DailyEmail"));
builder.Services.AddSingleton<IEmailSender, SmtpEmailSender>();
builder.Services.AddScoped<IDailyEmailService, DailyEmailService>();

// ----- ML Retraining Service (reuses ML Service HTTP client) -----
builder.Services.AddHttpClient<IMLRetrainingService, MLRetrainingService>(client =>
{
    client.BaseAddress = new Uri(config["MLService:BaseUrl"] ?? "http://localhost:8003");
    client.Timeout = TimeSpan.FromMinutes(130); // Long timeout for backfill + training
})
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .WaitAndRetryAsync(3, i => TimeSpan.FromSeconds(Math.Pow(2, i))))
.AddPolicyHandler(HttpPolicyExtensions
    .HandleTransientHttpError()
    .CircuitBreakerAsync(5, TimeSpan.FromSeconds(30)));

// ----- Hangfire -----
builder.Services.AddHangfire(hf => hf
    .SetDataCompatibilityLevel(CompatibilityLevel.Version_180)
    .UseSimpleAssemblyNameTypeSerializer()
    .UseRecommendedSerializerSettings()
    .UsePostgreSqlStorage(opts =>
        opts.UseNpgsqlConnection(config.GetConnectionString("DefaultConnection"))));
builder.Services.AddHangfireServer();

// ----- MudBlazor -----
builder.Services.AddMudServices();

// ----- API Controllers -----
builder.Services.AddControllers();

// ----- Blazor -----
builder.Services.AddRazorComponents()
    .AddInteractiveServerComponents();

var app = builder.Build();

// ----- Auto-migrate database -----
using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<MarketAnalysisDbContext>();
    await db.Database.MigrateAsync();
}

if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Error", createScopeForErrors: true);
    app.UseHsts();
}

app.UseHttpsRedirection();
app.UseStaticFiles();
app.UseAntiforgery();

// ----- API endpoints -----
app.MapControllers();

// ----- Hangfire dashboard -----
app.MapHangfireDashboard("/hangfire");

// ----- Schedule recurring jobs -----
RecurringJob.AddOrUpdate<IDailyScanService>(
    "daily-market-scan",
    service => service.RunFullScanAsync(CancellationToken.None),
    "0 18 * * 1-5", // 6:00 PM UTC weekdays (adjust to your timezone)
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

// Weekly ML retrain: Sundays at 2 AM ET — XGBoost + ensemble (fast, ~10 min)
RecurringJob.AddOrUpdate<IMLRetrainingService>(
    "weekly-ml-retrain",
    service => service.RunRetrainingAsync(new List<string> { "xgboost", "ensemble" }, CancellationToken.None),
    "0 2 * * 0",
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

// Monthly ML retrain: 1st Sunday at 1 AM ET — full XGBoost + LSTM + ensemble (~1 hr)
RecurringJob.AddOrUpdate<IMLRetrainingService>(
    "monthly-ml-retrain",
    service => service.RunRetrainingAsync(new List<string> { "xgboost", "lstm", "ensemble" }, CancellationToken.None),
    "0 1 1-7 * 0",
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

// Daily prediction evaluation: 7 PM ET (after daily scan completes)
RecurringJob.AddOrUpdate<IPredictionEvaluationService>(
    "daily-prediction-eval",
    service => service.EvaluateAsync(CancellationToken.None),
    "0 19 * * *",
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

// Daily pick scorecard: 7:30 PM ET weekdays (after the scan) — measure how past picks did vs SPY
RecurringJob.AddOrUpdate<IPickOutcomeService>(
    "daily-pick-outcomes",
    service => service.UpdateOutcomesAsync(CancellationToken.None),
    "30 19 * * 1-5",
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

// Watchlist email: 5:30 PM ET weekdays, before the scan so the two don't compete for the data service
RecurringJob.AddOrUpdate<DailyEmailService>(
    "daily-watchlist-email",
    service => service.RunScheduledAsync(CancellationToken.None),
    "30 17 * * 1-5",
    new RecurringJobOptions { TimeZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time") });

app.MapRazorComponents<App>()
    .AddInteractiveServerRenderMode();

app.Run();
