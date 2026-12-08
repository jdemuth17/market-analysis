using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace MarketAnalysis.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddPickOutcomes : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<double>(
                name: "BenchmarkReturn10d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "BenchmarkReturn1d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "BenchmarkReturn30d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "BenchmarkReturn5d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<DateOnly>(
                name: "EntryDate",
                table: "ScanReportEntries",
                type: "date",
                nullable: true);

            migrationBuilder.AddColumn<DateTime>(
                name: "OutcomeUpdatedAtUtc",
                table: "ScanReportEntries",
                type: "timestamp with time zone",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "Return10d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "Return1d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "Return30d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "Return5d",
                table: "ScanReportEntries",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "ScoringMethod",
                table: "ScanReportEntries",
                type: "text",
                nullable: true);

            // Existing entries recorded their scoring method only inside the Reasoning JSON.
            migrationBuilder.Sql(
                """UPDATE "ScanReportEntries" SET "ScoringMethod" = "Reasoning"->>'scoringMethod' WHERE "ScoringMethod" IS NULL;""");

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

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "BenchmarkReturn10d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "BenchmarkReturn1d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "BenchmarkReturn30d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "BenchmarkReturn5d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "EntryDate",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "OutcomeUpdatedAtUtc",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "Return10d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "Return1d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "Return30d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "Return5d",
                table: "ScanReportEntries");

            migrationBuilder.DropColumn(
                name: "ScoringMethod",
                table: "ScanReportEntries");

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 4, 16, 17, 37, 18, 870, DateTimeKind.Utc).AddTicks(3875));

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 4, 16, 17, 37, 18, 870, DateTimeKind.Utc).AddTicks(3877));

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 4, 16, 17, 37, 18, 870, DateTimeKind.Utc).AddTicks(3695), new DateTime(2026, 4, 16, 17, 37, 18, 870, DateTimeKind.Utc).AddTicks(3697) });
        }
    }
}
