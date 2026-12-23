"""
End-to-end run of the training and threshold-calibration jobs on a small synthetic dataset:
checks the models train on the configured feature groups only, split by date with a gap,
and that the ensemble and thresholds are fitted on predictions paired by stock and day.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from app.config import settings
from app.features.feature_sets import ALL_FEATURES, model_feature_columns
from app.models.model_registry import model_registry
from app.routers import train as train_router


def _synthetic_dataset(n_tickers=12, n_dates=260, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    rows = []
    for t in range(n_tickers):
        feats = rng.normal(size=(n_dates, len(ALL_FEATURES)))
        frame = pd.DataFrame(feats, columns=ALL_FEATURES)
        frame.insert(0, "date", dates)
        frame.insert(0, "ticker", f"T{t:02d}")
        frame.insert(0, "stock_id", t)
        signal = frame["rsi_14"] + 0.5 * frame["adx"]
        for cat, horizon in (("daytrade", 1), ("swingtrade", 5), ("shorttermhold", 10), ("longtermhold", 30)):
            label = (signal + rng.normal(scale=1.0, size=n_dates) > 1.0).astype(float)
            label[-horizon:] = np.nan  # no future prices for the last days
            frame[f"label_{cat}"] = label
            frame[f"return_{horizon}d"] = rng.normal(scale=0.02, size=n_dates)
        rows.append(frame)
    return pd.concat(rows).sort_values(["date", "ticker"]).reset_index(drop=True)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    (tmp_path / "training_data").mkdir()
    _synthetic_dataset().to_parquet(tmp_path / "training_data" / "training_dataset.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
    monkeypatch.setattr(settings, "xgboost_n_estimators", 40)
    monkeypatch.setattr(settings, "lstm_epochs", 2)
    monkeypatch.setattr(settings, "lstm_batch_size", 256)
    monkeypatch.setattr(settings, "lstm_sequence_length", 10)
    model_registry.xgboost_models.clear()
    model_registry.lstm_models.clear()
    model_registry.ensemble_weights = {}
    model_registry.calibration_thresholds = {}
    model_registry.set_normalizer(None)
    return tmp_path


def _train(categories):
    job = "t1"
    train_router._training_jobs[job] = {"status": "pending"}
    asyncio.run(train_router._run_training(job, ["xgboost", "lstm", "ensemble"], categories))
    status = train_router._training_jobs[job]
    assert status["status"] == "completed", status.get("error")
    return status


def test_training_uses_configured_features_and_date_split(workdir):
    _train(["SwingTrade", "LongTermHold"])
    expected = model_feature_columns()
    models = workdir / "models"

    # The normalizer (and so live prediction) uses exactly the model features
    norm = json.loads((models / "normalizer.json").read_text())
    assert list(norm["mean"].keys()) == expected
    assert model_registry.get_feature_columns() == expected

    summary = json.loads((models / "training_summary.json").read_text())
    assert summary["features"] == expected
    assert summary["feature_groups"] == ["technical", "sector"]

    meta = json.loads((models / "xgboost_swingtrade_metadata.json").read_text())
    assert meta["feature_names"] == expected
    assert meta["metrics"]["split"] == "purged_by_date"
    assert meta["metrics"]["gap_days"] == 5
    assert json.loads((models / "xgboost_longtermhold_metadata.json").read_text())["metrics"]["gap_days"] == 30

    # LSTM built for the same number of features
    assert model_registry.lstm_input_size(model_registry.lstm_models["SwingTrade"]) == len(expected)

    # Ensemble weights fitted on paired rows; the signal is learnable, so AUC beats chance
    ens = summary["metrics"]["ensemble"]["SwingTrade"]
    assert ens["paired_rows"] > 100
    assert summary["metrics"]["xgboost_swingtrade"]["auc"] > 0.6

    # The status page shows the new models without a restart
    assert model_registry.get_training_date() == summary["trained_at"]
    assert model_registry.get_model_metadata("SwingTrade") == meta


def test_calibration_runs_on_paired_predictions(workdir):
    _train(["SwingTrade"])
    job = "c1"
    train_router._calibration_jobs[job] = {"status": "pending"}
    asyncio.run(train_router._run_calibration(job))
    status = train_router._calibration_jobs[job]
    assert status["status"] == "completed", status.get("error")
    th = status["thresholds"]["SwingTrade"]
    assert 0 < th["xgboost"] < 1 and 0 < th["lstm"] < 1 and 0 < th["ensemble"] < 1
    saved = json.loads((workdir / "models" / "calibration.json").read_text())
    assert saved["thresholds"]["SwingTrade"] == th


def test_train_start_date_limits_rows(workdir, monkeypatch):
    monkeypatch.setattr(settings, "train_start_date", "2024-07-01")
    _train(["SwingTrade"])
    summary = json.loads((workdir / "models" / "training_summary.json").read_text())
    full = pd.read_parquet(workdir / "training_data" / "training_dataset.parquet")
    assert summary["dataset_rows"] == int((pd.to_datetime(full["date"]) >= "2024-07-01").sum())
