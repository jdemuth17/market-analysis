using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace MarketAnalysis.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class TurnOffDayTradeByDefault : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 30, 16, 43, 0, 472, DateTimeKind.Utc).AddTicks(8230));

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 30, 16, 43, 0, 472, DateTimeKind.Utc).AddTicks(8246));

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "EnabledCategories", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 30, 16, 43, 0, 472, DateTimeKind.Utc).AddTicks(7686), new[] { "SwingTrade", "ShortTermHold", "LongTermHold" }, new DateTime(2026, 12, 30, 16, 43, 0, 472, DateTimeKind.Utc).AddTicks(7687) });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7660));

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                column: "LastRefreshedUtc",
                value: new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7668));

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "EnabledCategories", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7316), new[] { "DayTrade", "SwingTrade", "ShortTermHold", "LongTermHold" }, new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7316) });
        }
    }
}
