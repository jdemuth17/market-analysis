using MarketAnalysis.Core.Entities;

namespace MarketAnalysis.Core.Interfaces;

public interface IRepository<T> where T : class
{
    Task<T?> GetByIdAsync(int id);
    Task<List<T>> GetAllAsync();
    Task<T> AddAsync(T entity);
    Task AddRangeAsync(IEnumerable<T> entities);
    Task UpdateAsync(T entity);
    Task DeleteAsync(T entity);
    Task SaveChangesAsync();
}

public interface IStockRepository : IRepository<Stock>
{
    Task<Stock?> GetByTickerAsync(string ticker);
    Task<List<Stock>> GetByTickersAsync(IEnumerable<string> tickers);
    Task<Stock> GetOrCreateAsync(string ticker, string? name = null);
    Task<List<Stock>> SearchAsync(string query, int maxResults = 20);
}

public interface IPriceHistoryRepository : IRepository<PriceHistory>
{
    Task<List<PriceHistory>> GetByStockAsync(int stockId, int days = 365);
    Task<List<PriceHistory>> GetByStockAndDateRangeAsync(int stockId, DateOnly from, DateOnly to);
    Task<PriceHistory?> GetLatestAsync(int stockId);
    Task<Dictionary<int, PriceHistory>> GetLatestForStocksAsync(IEnumerable<int> stockIds);
    /// <summary>Daily closes on or after <paramref name="from"/>, per stock, sorted by date ascending.</summary>
    Task<Dictionary<int, List<Scoring.DailyClose>>> GetClosesForStocksAsync(IEnumerable<int> stockIds, DateOnly from);
    Task UpsertRangeAsync(int stockId, IEnumerable<PriceHistory> prices);
}

public interface ITechnicalSignalRepository : IRepository<TechnicalSignal>
{
    Task<List<TechnicalSignal>> GetByStockAsync(int stockId, int days = 30);
    Task<List<TechnicalSignal>> GetByDateAsync(DateOnly date);
    Task<List<TechnicalSignal>> GetRecentByStockAsync(int stockId, int limit = 10);
    Task<List<TechnicalSignal>> GetAllRecentAsync(int days = 7);
    Task<Dictionary<int, List<TechnicalSignal>>> GetRecentForStocksAsync(IEnumerable<int> stockIds, int days = 30);
}

public interface IFundamentalRepository : IRepository<FundamentalSnapshot>
{
    Task<FundamentalSnapshot?> GetLatestByStockAsync(int stockId);
    Task<Dictionary<int, FundamentalSnapshot>> GetLatestForStocksAsync(IEnumerable<int> stockIds);
    Task<List<FundamentalSnapshot>> GetByStockAsync(int stockId, int limit = 10);
}

public interface ISentimentRepository : IRepository<SentimentScore>
{
    Task<List<SentimentScore>> GetByStockAsync(int stockId, int days = 30);
    Task<List<SentimentScore>> GetByStockAndDateAsync(int stockId, DateOnly date);
    Task<List<SentimentScore>> GetLatestByStockAsync(int stockId);
    Task<Dictionary<int, List<SentimentScore>>> GetLatestForStocksAsync(IEnumerable<int> stockIds);
}

public interface IScanReportRepository : IRepository<ScanReport>
{
    Task<List<ScanReport>> GetByDateAsync(DateOnly date);
    Task<ScanReport?> GetLatestByCategoryAsync(Enums.ReportCategory category);
    Task<List<ScanReport>> GetRecentAsync(int limit = 20);
    Task<ScanReport?> GetWithEntriesAsync(int reportId);
    /// <summary>Entries from reports dated on or after <paramref name="from"/> that are missing at least one outcome. Tracked, with ScanReport and Stock loaded.</summary>
    Task<List<ScanReportEntry>> GetEntriesMissingOutcomesAsync(DateOnly from);
    /// <summary>Entries from reports dated on or after <paramref name="from"/> with at least the 1-day outcome. Read-only, with ScanReport and Stock loaded.</summary>
    Task<List<ScanReportEntry>> GetEntriesWithOutcomesAsync(DateOnly from);
    /// <summary>Number of entries from reports dated on or after <paramref name="from"/> that have no outcome yet.</summary>
    Task<int> CountEntriesAwaitingOutcomeAsync(DateOnly from);
}

public interface IWatchListRepository : IRepository<WatchList>
{
    Task<WatchList?> GetWithItemsAsync(int watchListId);
    Task<List<WatchList>> GetAllWithItemCountAsync();
    Task AddItemAsync(int watchListId, int stockId);
    Task RemoveItemAsync(int watchListId, int stockId);
    Task<bool> IsStockInWatchListAsync(int watchListId, int stockId);
}

public interface IUserScanConfigRepository : IRepository<UserScanConfig>
{
    Task<UserScanConfig?> GetDefaultAsync();
    Task SetDefaultAsync(int configId);
}

public interface IIndexDefinitionRepository : IRepository<IndexDefinition>
{
    Task<List<IndexDefinition>> GetEnabledAsync();
    Task<IndexDefinition?> GetByNameAsync(string name);
}

public interface IAiPredictionRepository : IRepository<AiPrediction>
{
    Task<List<AiPrediction>> GetByStockAsync(int stockId, int limit = 50);
    Task<List<AiPrediction>> GetRecentAsync(int days = 30);
    Task<List<AiPrediction>> GetUnevaluatedAsync(int horizonDays);
    Task<DTOs.PredictionAccuracyDto> GetAccuracyStatsAsync();
}
