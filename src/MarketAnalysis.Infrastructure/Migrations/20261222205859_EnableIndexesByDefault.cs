using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace MarketAnalysis.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class EnableIndexesByDefault : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "IsEnabled", "LastRefreshedUtc" },
                values: new object[] { true, new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7660) });

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                columns: new[] { "IsEnabled", "LastRefreshedUtc" },
                values: new object[] { true, new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7668) });

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7316), new DateTime(2026, 12, 22, 20, 58, 59, 156, DateTimeKind.Utc).AddTicks(7316) });
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "IsEnabled", "LastRefreshedUtc" },
                values: new object[] { false, new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3453) });

            migrationBuilder.UpdateData(
                table: "IndexDefinitions",
                keyColumn: "Id",
                keyValue: 2,
                columns: new[] { "IsEnabled", "LastRefreshedUtc" },
                values: new object[] { false, new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3460) });

            migrationBuilder.UpdateData(
                table: "UserScanConfigs",
                keyColumn: "Id",
                keyValue: 1,
                columns: new[] { "CreatedAtUtc", "UpdatedAtUtc" },
                values: new object[] { new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3164), new DateTime(2026, 12, 9, 20, 57, 4, 909, DateTimeKind.Utc).AddTicks(3165) });
        }
    }
}
