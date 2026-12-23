import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from app.models.model_registry import CATEGORIES

logger = logging.getLogger(__name__)
router = APIRouter()

# Simple in-memory job tracking
_training_jobs: dict[str, dict] = {}


class TrainRequest(BaseModel):
    models: list[str] = ["xgboost", "lstm", "ensemble"]
    categories: list[str] = CATEGORIES


class TrainResponse(BaseModel):
    status: str
    job_id: str
    message: str


class TrainStatus(BaseModel):
    job_id: str
    status: str  # pending, running, completed, failed
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metrics: Optional[dict] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Shared helpers: validation rows and per-(ticker, date) predictions
# ---------------------------------------------------------------------------

def _category_rows(dataset, label_col: str, category: str):
    """
    Rows with a label for this category, plus a mask of the validation rows: the most recent
    dates, split by date with a gap of the label horizon (see app/models/splits.py).
    """
    from app.config import settings
    from app.models.splits import purged_time_split, LABEL_HORIZON_DAYS

    valid = dataset[dataset[label_col].notna()].reset_index(drop=True)
    train_mask, val_mask = purged_time_split(
        valid["date"], settings.validation_fraction, LABEL_HORIZON_DAYS[category])
    return valid, train_mask, val_mask


def _lstm_predict(lstm_model, X_seq):
    """Batched LSTM inference; returns a 1-D array of probabilities."""
    import numpy as np
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    from app.config import settings

    if len(X_seq) == 0:
        return np.array([])
    lstm_model.eval()
    device = next(lstm_model.parameters()).device
    ds = TensorDataset(torch.from_numpy(np.asarray(X_seq, dtype=np.float32)))
    loader = DataLoader(ds, batch_size=max(1, int(settings.lstm_batch_size)), shuffle=False, num_workers=0)
    preds = []
    with torch.no_grad():
        for (Xb,) in loader:
            prob, _ = lstm_model(Xb.to(device))
            preds.append(prob.view(-1).cpu().numpy())
    return np.concatenate(preds)


def _xgb_val_predictions(xgb_model, normalizer, valid, val_mask, feature_cols, label_col):
    """XGBoost probabilities for validation rows, keyed by ticker and date."""
    import pandas as pd

    rows = valid[val_mask]
    X_val = normalizer.transform(rows[feature_cols])
    if not isinstance(X_val, pd.DataFrame):
        X_val = pd.DataFrame(X_val, columns=feature_cols)
    return pd.DataFrame({
        "ticker": rows["ticker"].values,
        "date": pd.to_datetime(rows["date"]).values,
        "xgb": xgb_model.predict_proba(X_val[feature_cols])[:, 1],
        "label": rows[label_col].astype(int).values,
    })


def _lstm_val_predictions(lstm_model, valid, val_mask, feature_cols, label_col):
    """
    LSTM probabilities for validation rows, keyed by ticker and date. Sequences may reach back
    into the days before the validation period for their inputs, as they would live.
    """
    import numpy as np
    import pandas as pd
    from app.config import settings
    from app.features.sequence_builder import build_training_sequences

    if lstm_model.lstm1.input_size != len(feature_cols):
        logger.warning(
            f"LSTM expects {lstm_model.lstm1.input_size} features but {len(feature_cols)} are in use; "
            "retrain the LSTM too. Skipping its predictions.")
        return pd.DataFrame(columns=["ticker", "date", "lstm", "label"])
    val_dates = pd.to_datetime(valid.loc[val_mask, "date"])
    val_start = val_dates.min()
    all_dates = np.sort(pd.to_datetime(valid["date"]).unique())
    first = all_dates[max(0, np.searchsorted(all_dates, val_start) - settings.lstm_sequence_length)]
    window = valid[pd.to_datetime(valid["date"]) >= first]

    X_seq, y_cls, _, keys = build_training_sequences(
        dataset=window, feature_cols=feature_cols, label_col=label_col, return_keys=True)
    if len(X_seq) == 0:
        return pd.DataFrame(columns=["ticker", "date", "lstm", "label"])
    keep = (keys["date"] >= val_start).values
    return pd.DataFrame({
        "ticker": keys["ticker"].values[keep],
        "date": keys["date"].values[keep],
        "lstm": _lstm_predict(lstm_model, X_seq[keep]),
        "label": y_cls[keep].astype(int),
    })


async def _run_training(job_id: str, models: list[str], categories: list[str]):
    """Background training task."""
    _training_jobs[job_id]["status"] = "running"
    _training_jobs[job_id]["started_at"] = datetime.utcnow().isoformat()
    metrics = {}

    try:
        import pandas as pd
        from app.models.xgboost_model import XGBoostScorer
        from app.models.model_registry import model_registry
        from app.features.feature_sets import model_feature_columns
        from app.features.normalizer import FeatureNormalizer
        from app.models.splits import purged_time_split, LABEL_HORIZON_DAYS
        from app.config import settings

        model_dir = Path(settings.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        parquet_path = Path("training_data") / "training_dataset.parquet"
        if not parquet_path.exists():
            raise RuntimeError(
                f"Training dataset not found at {parquet_path}. Run backfill first."
            )

        dataset = pd.read_parquet(parquet_path)
        if settings.train_start_date:
            dataset = dataset[pd.to_datetime(dataset["date"]) >= pd.Timestamp(settings.train_start_date)]
            logger.info(f"Using rows from {settings.train_start_date}: {len(dataset)} rows")
        logger.info(f"Loaded training dataset: {len(dataset)} rows, {len(dataset.columns)} columns")

        # Ensure dataset is sorted by date for time-ordered splits
        if "date" in dataset.columns:
            dataset = dataset.sort_values("date").reset_index(drop=True)

        # Feature columns the models use (settings.feature_groups), present in the dataset
        feature_cols = model_feature_columns(dataset.columns)
        if not feature_cols:
            raise RuntimeError("No feature columns found in training dataset")

        logger.info(f"Using {len(feature_cols)} features ({settings.feature_groups}) for training")

        # Fit the normalizer on the training period only, so validation statistics don't leak in.
        # Its keys also record which features (in which order) these models expect.
        normalizer = FeatureNormalizer()
        all_features_df = dataset[feature_cols]
        norm_train_mask, _ = purged_time_split(dataset["date"], settings.validation_fraction, 0)
        normalizer.fit(all_features_df[norm_train_mask])
        normalizer_path = model_dir / "normalizer.json"
        normalizer.save(normalizer_path)
        model_registry.set_normalizer(normalizer)  # live predictions use the new feature list now
        logger.info(f"Fitted and saved normalizer with {len(feature_cols)} features")

        # Normalize the training features
        X_normalized = normalizer.transform(all_features_df)

        if "xgboost" in models:
            logger.info("Training XGBoost models...")

            for category in categories:
                if category not in CATEGORIES:
                    continue

                label_col = f"label_{category.lower()}"
                if label_col not in dataset.columns:
                    logger.warning(f"No labels for {category}, skipping")
                    continue

                # Drop rows without labels
                valid_mask = dataset[label_col].notna()
                X = X_normalized[valid_mask].reset_index(drop=True)
                y = dataset.loc[valid_mask, label_col].astype(int).reset_index(drop=True)
                row_dates = dataset.loc[valid_mask, "date"].reset_index(drop=True)

                if len(X) < 100:
                    logger.warning(f"Too few samples for {category} ({len(X)}), skipping")
                    continue

                scorer = XGBoostScorer(category)
                cat_metrics = scorer.train(
                    X, y, dates=row_dates, gap_days=LABEL_HORIZON_DAYS[category])
                metrics[f"xgboost_{category.lower()}"] = cat_metrics

                # Save model
                model_path = model_dir / f"xgboost_{category.lower()}.json"
                scorer.save(model_path)

                # Save metadata (metrics, feature importance)
                meta_path = model_dir / f"xgboost_{category.lower()}_metadata.json"
                scorer.save_metadata(meta_path)

                # Register in model_registry for immediate use
                model_registry.xgboost_models[category] = scorer.model

                logger.info(
                    f"Trained {category}: AUC={cat_metrics['auc']:.3f}, "
                    f"CV_AUC={cat_metrics['cv_auc_mean']:.3f}"
                )

        # LSTM training: build per-stock sequences, train 4 models
        if "lstm" in models:
            logger.info("Training LSTM models...")
            from app.models.lstm_trainer import LSTMTrainer
            from app.features.sequence_builder import build_training_sequences

            # Map category to its return column for regression head
            return_col_map = {
                "DayTrade": "return_1d",
                "SwingTrade": "return_5d",
                "ShortTermHold": "return_10d",
                "LongTermHold": "return_30d",
            }

            for category in categories:
                if category not in CATEGORIES:
                    continue

                label_col = f"label_{category.lower()}"
                return_col = return_col_map.get(category)

                if label_col not in dataset.columns:
                    logger.warning(f"No labels for LSTM {category}, skipping")
                    continue

                # Build per-stock sequences (no cross-stock contamination)
                X_seq, y_cls, y_reg, seq_keys = build_training_sequences(
                    dataset=dataset,
                    feature_cols=feature_cols,
                    label_col=label_col,
                    return_col=return_col,
                    return_keys=True,
                )

                if len(X_seq) < 100:
                    logger.warning(f"Too few LSTM sequences for {category} ({len(X_seq)}), skipping")
                    continue

                # Split by date with a purge gap (sequences are grouped by stock, so a split by
                # position would test on other stocks over the same dates)
                seq_train, seq_val = purged_time_split(
                    seq_keys["date"], settings.validation_fraction, LABEL_HORIZON_DAYS[category])
                X_train_seq = X_seq[seq_train]
                y_cls_train = y_cls[seq_train]
                y_reg_train = y_reg[seq_train] if y_reg is not None else None
                X_val_seq = X_seq[seq_val]
                y_cls_val = y_cls[seq_val]
                y_reg_val = y_reg[seq_val] if y_reg is not None else None

                trainer = LSTMTrainer(category)
                cat_metrics = trainer.train(
                    X_train_seq, y_cls_train, y_reg_train,
                    X_val_seq, y_cls_val, y_reg_val,
                )
                metrics[f"lstm_{category.lower()}"] = cat_metrics

                # Save model and metadata
                lstm_path = model_dir / f"lstm_{category.lower()}.pt"
                trainer.save(lstm_path)

                lstm_meta_path = model_dir / f"lstm_{category.lower()}_metadata.json"
                trainer.save_metadata(lstm_meta_path)

                # Register for immediate use
                model_registry.lstm_models[category] = trainer.model

                logger.info(
                    f"LSTM {category}: AUC={cat_metrics['auc']:.3f}, "
                    f"epochs={cat_metrics['total_epochs']}, "
                    f"time={cat_metrics['training_time_sec']}s"
                )

        # Ensemble calibration: learn XGBoost/LSTM weights per category on validation rows,
        # pairing both models' predictions for the same stock and day
        if "ensemble" in models:
            logger.info("Calibrating ensemble weights...")
            from app.models.ensemble import EnsembleScorer
            from app.models.splits import align_on_keys

            ensemble_scorer = EnsembleScorer()
            ensemble_metrics = {}

            for category in categories:
                if category not in CATEGORIES:
                    continue

                has_xgb = category in model_registry.xgboost_models
                has_lstm = category in model_registry.lstm_models
                if not (has_xgb and has_lstm):
                    logger.info(f"Ensemble {category}: skipping (need both XGBoost + LSTM)")
                    continue

                label_col = f"label_{category.lower()}"
                if label_col not in dataset.columns:
                    continue

                valid, _, val_mask = _category_rows(dataset, label_col, category)
                xgb_df = _xgb_val_predictions(
                    model_registry.xgboost_models[category], normalizer, valid, val_mask, feature_cols, label_col)
                lstm_df = _lstm_val_predictions(
                    model_registry.lstm_models[category], valid, val_mask, feature_cols, label_col)
                paired = align_on_keys(xgb_df, lstm_df.drop(columns=["label"]))

                if len(paired) < 50:
                    logger.warning(f"Too few paired validation predictions for {category} ({len(paired)})")
                    continue

                weights = ensemble_scorer.calibrate(
                    category, paired["xgb"].values, paired["lstm"].values, paired["label"].values)
                ensemble_metrics[category] = {**weights, "paired_rows": len(paired)}

            if ensemble_scorer.weights:
                weights_path = model_dir / "ensemble_weights.json"
                ensemble_scorer.save(weights_path)
                model_registry.ensemble_weights = ensemble_scorer.weights
                metrics["ensemble"] = ensemble_metrics
                logger.info(f"Ensemble calibrated for {list(ensemble_scorer.weights.keys())}")
            else:
                metrics["ensemble"] = {"status": "no_categories_calibrated"}

        # Save overall training summary
        summary = {
            "trained_at": datetime.utcnow().isoformat(),
            "dataset_rows": len(dataset),
            "feature_count": len(feature_cols),
            "feature_groups": list(settings.feature_groups),
            "features": feature_cols,
            "validation": {
                "fraction": settings.validation_fraction,
                "split": "by date, gap = label horizon in trading days",
            },
            "xgboost_categories": [
                c for c in categories
                if f"xgboost_{c.lower()}" in metrics
            ],
            "lstm_categories": [
                c for c in categories
                if f"lstm_{c.lower()}" in metrics
            ],
            "ensemble_categories": list(model_registry.ensemble_weights.keys()),
            "metrics": metrics,
        }
        summary_path = model_dir / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        model_registry.load_metadata(model_dir)

        # Archive to history for performance tracking
        history_dir = model_dir / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        history_path = history_dir / f"training_summary_{timestamp}.json"
        with open(history_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        _training_jobs[job_id]["status"] = "completed"
        _training_jobs[job_id]["metrics"] = metrics

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        _training_jobs[job_id]["status"] = "failed"
        _training_jobs[job_id]["error"] = str(e)

    _training_jobs[job_id]["completed_at"] = datetime.utcnow().isoformat()


@router.post("/train", response_model=TrainResponse)
async def start_training(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
):
    """Trigger model training as a background job."""
    job_id = str(uuid.uuid4())[:8]

    _training_jobs[job_id] = {
        "status": "pending",
        "models": request.models,
        "categories": request.categories,
    }

    background_tasks.add_task(_run_training, job_id, request.models, request.categories)

    return TrainResponse(
        status="started",
        job_id=job_id,
        message=f"Training {request.models} for {request.categories}",
    )


@router.get("/train/{job_id}/status", response_model=TrainStatus)
async def get_training_status(job_id: str):
    """Check the status of a training job."""
    if job_id not in _training_jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = _training_jobs[job_id]
    return TrainStatus(
        job_id=job_id,
        status=job.get("status", "unknown"),
        started_at=job.get("started_at"),
        completed_at=job.get("completed_at"),
        metrics=job.get("metrics"),
        error=job.get("error"),
    )


# ---------------------------------------------------------------------------
# Threshold calibration endpoint
# ---------------------------------------------------------------------------

_calibration_jobs: dict[str, dict] = {}


class CalibrateResponse(BaseModel):
    status: str
    job_id: str
    message: str


class CalibrateStatus(BaseModel):
    job_id: str
    status: str
    thresholds: Optional[dict] = None
    error: Optional[str] = None
    completed_at: Optional[str] = None


def _best_f1_threshold(y_true, y_probs) -> float:
    """Return the probability threshold that maximises F1 on the given data."""
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    return float(thresholds[int(f1.argmax())])


async def _run_calibration(job_id: str):
    """Background calibration task: find optimal F1 thresholds on val data and persist them."""
    _calibration_jobs[job_id]["status"] = "running"
    try:
        import pandas as pd

        from app.features.feature_sets import model_feature_columns
        from app.models.model_registry import model_registry, CATEGORIES
        from app.models.splits import align_on_keys
        from app.config import settings

        parquet_path = Path("training_data") / "training_dataset.parquet"
        if not parquet_path.exists():
            raise RuntimeError("Training dataset not found at training_data/training_dataset.parquet")

        dataset = pd.read_parquet(parquet_path)
        if settings.train_start_date:
            dataset = dataset[pd.to_datetime(dataset["date"]) >= pd.Timestamp(settings.train_start_date)]
            logger.info(f"Using rows from {settings.train_start_date}: {len(dataset)} rows")
        if "date" in dataset.columns:
            dataset = dataset.sort_values("date").reset_index(drop=True)

        normalizer = model_registry.get_normalizer()
        if normalizer is None:
            raise RuntimeError("No normalizer loaded. Train the models first.")
        # Use exactly the features the loaded models were trained on
        feature_cols = model_registry.get_feature_columns()
        missing = [c for c in feature_cols if c not in dataset.columns]
        if missing:
            raise RuntimeError(f"Dataset is missing model features: {missing}")
        model_dir = Path(settings.model_dir)
        thresholds: dict[str, dict] = {}

        for category in CATEGORIES:
            label_col = f"label_{category.lower()}"
            if label_col not in dataset.columns or category not in model_registry.xgboost_models:
                logger.warning(f"Skipping calibration for {category}: missing labels or model")
                continue

            valid, _, val_mask = _category_rows(dataset, label_col, category)
            if val_mask.sum() < 100:
                logger.warning(f"Too few val samples for {category}, skipping")
                continue

            xgb_df = _xgb_val_predictions(
                model_registry.xgboost_models[category], normalizer, valid, val_mask, feature_cols, label_col)
            xgb_thresh = _best_f1_threshold(xgb_df["label"].values, xgb_df["xgb"].values)

            # LSTM + ensemble threshold, on predictions paired by stock and day
            lstm_thresh = None
            ensemble_thresh = None
            if category in model_registry.lstm_models:
                lstm_df = _lstm_val_predictions(
                    model_registry.lstm_models[category], valid, val_mask, feature_cols, label_col)
                if len(lstm_df) >= 50:
                    lstm_thresh = _best_f1_threshold(lstm_df["label"].values, lstm_df["lstm"].values)

                    paired = align_on_keys(xgb_df, lstm_df.drop(columns=["label"]))
                    if len(paired) >= 50:
                        w = model_registry.ensemble_weights.get(category, {"xgboost": 0.5, "lstm": 0.5})
                        ens_probs = w["xgboost"] * paired["xgb"].values + w["lstm"] * paired["lstm"].values
                        ensemble_thresh = _best_f1_threshold(paired["label"].values, ens_probs)

            thresholds[category] = {
                "xgboost": round(float(xgb_thresh), 4),
                "lstm": round(float(lstm_thresh), 4) if lstm_thresh is not None else 0.5,
                "ensemble": round(float(ensemble_thresh), 4) if ensemble_thresh is not None else round(float(xgb_thresh), 4),
            }
            logger.info(
                f"Calibrated {category}: "
                f"xgb={thresholds[category]['xgboost']:.3f}  "
                f"lstm={thresholds[category]['lstm']:.3f}  "
                f"ensemble={thresholds[category]['ensemble']:.3f}"
            )

        # Persist calibration thresholds
        calibration_path = model_dir / "calibration.json"
        with open(calibration_path, "w") as f:
            json.dump(
                {"calibrated_at": datetime.utcnow().isoformat(), "thresholds": thresholds},
                f,
                indent=2,
            )

        # Hot-reload into the running registry
        model_registry.calibration_thresholds = thresholds

        _calibration_jobs[job_id]["status"] = "completed"
        _calibration_jobs[job_id]["thresholds"] = thresholds
        logger.info(f"Calibration complete: {list(thresholds.keys())}")

    except Exception as e:
        logger.error(f"Calibration failed: {e}", exc_info=True)
        _calibration_jobs[job_id]["status"] = "failed"
        _calibration_jobs[job_id]["error"] = str(e)

    _calibration_jobs[job_id]["completed_at"] = datetime.utcnow().isoformat()


@router.post("/calibrate", response_model=CalibrateResponse)
async def calibrate_thresholds(background_tasks: BackgroundTasks):
    """Sweep decision thresholds on validation data to maximise F1 per model/category."""
    job_id = str(uuid.uuid4())[:8]
    _calibration_jobs[job_id] = {"status": "pending"}
    background_tasks.add_task(_run_calibration, job_id)
    return CalibrateResponse(
        status="started",
        job_id=job_id,
        message="Threshold calibration running in background",
    )


@router.get("/calibrate/{job_id}/status", response_model=CalibrateStatus)
async def get_calibration_status(job_id: str):
    """Check the status of a calibration job."""
    if job_id not in _calibration_jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    job = _calibration_jobs[job_id]
    return CalibrateStatus(
        job_id=job_id,
        status=job.get("status", "unknown"),
        thresholds=job.get("thresholds"),
        error=job.get("error"),
        completed_at=job.get("completed_at"),
    )
