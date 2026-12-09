using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace MarketAnalysis.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class ClearMisleadingMlLabels : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            // ML-ranked entries used to store "Bullish"/"Bearish" from an uncalibrated upside score
            // and an ML feature name as the "pattern". Neither meant what the columns say.
            migrationBuilder.Sql(
                """UPDATE "ScanReportEntries" SET "Direction" = NULL, "PatternDetected" = NULL WHERE "ScoringMethod" = 'ml_ensemble';""");

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3453));

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3460));

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3164), new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3165) });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 8, 17, 20, 58, 526, DateTimeKind.Utc).AddTicks(2268));

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 8, 17, 20, 58, 526, DateTimeKind.Utc).AddTicks(2273));

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 8, 17, 20, 58, 526, DateTimeKind.Utc).AddTicks(2046), new DateTime(2026, 12, 8, 17, 20, 58, 526, DateTimeKind.Utc).AddTicks(2047) });
        }
    }
}
