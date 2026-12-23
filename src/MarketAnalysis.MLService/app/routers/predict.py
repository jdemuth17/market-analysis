import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.connection import get_session
from app.db.queries import get_stocks_by_tickers
from app.features.feature_builder import FeatureBuilder
from app.features.feature_sets import ALL_FEATURES
from app.features.sequence_builder import live_sequence
from app.models.model_registry import model_registry, CATEGORIES

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_TICKERS = 500  # the web app sends larger lists in several requests


class PredictRequest(BaseModel):
    tickers: list[str]
    categories: list[str] = CATEGORIES
    as_of_date: Optional[date] = None
    include_shap: bool = True


class FeatureImpact(BaseModel):
    feature: str
    impact: float
    value: float


class StockPrediction(BaseModel):
    ticker: str
    category: str
    xgboost_score: float
    lstm_score: Optional[float] = None
    ensemble_score: float
    predicted_return_pct: Optional[float] = None
    confidence: float
    optimal_threshold: Optional[float] = None  # calibrated decision threshold (0-100 scale)
    top_features: list[FeatureImpact] = []


class PredictResponse(BaseModel):
    predictions: list[StockPrediction]
    total_tickers: int
    categories_scored: list[str]
    model_version: Optional[str] = None


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: PredictRequest,
    session: AsyncSession = Depends(get_session),
):
    """Score stocks using the XGBoost + LSTM ensemble."""
    if not model_registry.has_models():
        raise HTTPException(
            status_code=503,
            detail="No trained models available. Run backfill and training first.",
        )

    # Validate categories
    valid_categories = [c for c in request.categories if c in CATEGORIES]
    if not valid_categories:
        raise HTTPException(status_code=400, detail=f"Invalid categories. Must be one of: {CATEGORIES}")

    # Validate tickers list
    if not request.tickers:
        raise HTTPException(status_code=400, detail="At least one ticker is required")
    if len(request.tickers) > MAX_TICKERS:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_TICKERS} tickers per request")

    # Look up stocks
    stocks = await get_stocks_by_tickers(session, request.tickers)
    if not stocks:
        raise HTTPException(status_code=404, detail="No matching stocks found")

    as_of = request.as_of_date or date.today()
    normalizer = model_registry.get_normalizer()
    model_cols = model_registry.get_feature_columns()

    recent = await FeatureBuilder(session).build_recent_features(stocks, as_of, model_cols)
    scored = [s for s in stocks if s.Id in recent]

    predictions = []
    if scored:
        # Heavy model work runs in a thread so health checks keep answering
        predictions = await run_in_threadpool(
            _score, scored, recent, valid_categories, model_cols, normalizer, request.include_shap)

    return PredictResponse(
        predictions=predictions,
        total_tickers=len(stocks),
        categories_scored=valid_categories,
        model_version=model_registry.get_training_date(),
    )


def _score(stocks, recent, categories, model_cols, normalizer, include_shap) -> list[StockPrediction]:
    """Score all stocks together, one category at a time."""
    from app.models.xgboost_model import XGBoostScorer
    from app.routers.monitor import log_prediction

    today = pd.concat([recent[s.Id].tail(1) for s in stocks], ignore_index=True)
    # Normalize features (match training distribution)
    X = today[model_cols].astype(float)
    if normalizer is not None:
        X = normalizer.transform(X)[model_cols]
    sequences = [live_sequence(recent[s.Id], model_cols) for s in stocks]

    predictions = []
    for category in categories:
        if category not in model_registry.xgboost_models:
            continue
        xgb_model = model_registry.xgboost_models[category]
        xgb_probs = xgb_model.predict_proba(X)[:, 1]
        lstm_probs = _lstm_probabilities(category, sequences, len(model_cols))
        weights = model_registry.ensemble_weights.get(category)

        # SHAP explanations (on normalized features, mapped to original names)
        explanations = [[] for _ in stocks]
        if include_shap:
            scorer = XGBoostScorer(category)
            scorer.model = xgb_model
            explanations = scorer.get_shap_explanations(X, top_n=5)

        for i, stock in enumerate(stocks):
            xgb_prob = float(xgb_probs[i])
            lstm_prob = lstm_probs[i]
            blended = lstm_prob is not None and weights is not None
            score = weights["xgboost"] * xgb_prob + weights["lstm"] * lstm_prob if blended else xgb_prob
            # The cut-off must come from the same kind of score
            threshold = model_registry.get_calibration_threshold(category, "ensemble" if blended else "xgboost")

            predictions.append(StockPrediction(
                ticker=stock.Ticker,
                category=category,
                xgboost_score=round(xgb_prob * 100, 1),
                lstm_score=round(lstm_prob * 100, 1) if lstm_prob is not None else None,
                ensemble_score=round(score * 100, 1),
                confidence=round(xgb_prob, 3),
                optimal_threshold=round(threshold * 100, 1) if threshold is not None else None,
                top_features=[FeatureImpact(**f) for f in explanations[i]],
            ))
            # Log for monitoring/drift detection
            log_prediction(category, score * 100, today.loc[i, ALL_FEATURES].to_dict())
    return predictions


def _lstm_probabilities(category: str, sequences: list, feature_count: int) -> list[Optional[float]]:
    """LSTM probability per stock; None where the model or the stock's sequence is unavailable."""
    result: list[Optional[float]] = [None] * len(sequences)
    model = model_registry.lstm_models.get(category)
    if model is None:
        return result
    if model_registry.lstm_input_size(model) != feature_count:
        logger.warning(f"LSTM {category} was trained on a different feature set; using XGBoost only")
        return result
    usable = [i for i, seq in enumerate(sequences) if seq is not None]
    if usable:
        from app.routers.train import _lstm_predict
        for i, prob in zip(usable, _lstm_predict(model, np.stack([sequences[i] for i in usable]))):
            result[i] = float(prob)
    return result
