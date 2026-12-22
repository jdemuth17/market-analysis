# Rebuilding and retraining the ML models

The training dataset is rebuilt from Yahoo Finance, so it can be recreated on an empty database.

## Which features the models use

Set by `ML_FEATURE_GROUPS` (default `["technical","sector"]`, see
`src/MarketAnalysis.MLService/app/features/feature_sets.py`).

| Group | In training by default | Why |
|---|---|---|
| technical | yes | Rebuilt from price history for any past date |
| sector | yes | Rebuilt from price history for any past date |
| fundamental | no | Yahoo only gives today's snapshot, so every historical row would be 0 |
| sentiment | no | Only exists from the day the app started recording it |

Fundamentals and sentiment still feed the formula scoring and the report columns, and
sentiment is still recorded every scan and exported to the training dataset.

## Rebuild from an empty database

1. Start Postgres and both Python services: `docker compose up -d --build`. No `.env` is
   needed. To train on an NVIDIA GPU, add `-f docker-compose.yml -f docker-compose.gpu.yml`
   after `docker compose`.
2. Start the web app: `dotnet run --project src/MarketAnalysis.Web`. It creates the tables
   on startup.
3. Open **ML Management** in the app, tick **XGBoost, LSTM and Ensemble**, and click
   **Start Full Retraining**. It runs, in order:
   1. backfill: about 3 years of daily prices for the S&P 500 and NASDAQ 100
      (`ML_BACKFILL_INDEXES`), each stock's sector, chart patterns, and the training labels.
      It stops if Yahoo returns too few sectors; run it again later to pick up where it left off;
   2. training, split by date with a gap the length of each label's horizon;
   3. threshold calibration for the new models;
   4. a status check.

   The first run after a rebuild must include LSTM: an LSTM trained on a different feature
   set is skipped at prediction time (XGBoost-only scoring) until it is retrained.
4. Compare the new metrics in `trained_models/training_summary.json` with the saved runs in
   `trained_models/history/`. Older runs were split by row position without a gap, so expect
   somewhat lower AUC: that is the honest number, not a regression.

## Adding sentiment back later

Once several months of daily sentiment have been recorded:

1. Run the backfill's `labels` phase so the dataset export picks up the recorded sentiment.
2. Train once with `ML_FEATURE_GROUPS='["technical","sector"]'` and once with
   `ML_FEATURE_GROUPS='["technical","sector","sentiment"]'`, and compare validation AUC and,
   over the following weeks, the Scorecard.
   For both runs set `ML_TRAIN_START_DATE` to the day sentiment recording began, so the
   model isn't mostly looking at the "no data" placeholder and the comparison is fair.
3. Keep sentiment only if it helps.

Back up the database (`pg_dump`) regularly: recorded sentiment cannot be downloaded again.
