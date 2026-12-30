"""Pydantic models for AI analysis structured outputs."""

from pydantic import BaseModel, Field, model_validator
from typing import Literal


class SentimentAnalysisResponse(BaseModel):
    """Structured sentiment response from Ollama."""
    positive: float = Field(..., ge=0.0, le=1.0)
    negative: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)
    label: str = Field(..., pattern="^(positive|negative|neutral)$")


class TradeLevelResponse(BaseModel):
    """LLM-suggested trade levels with rationale."""
    entry: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    profit_target: float = Field(..., gt=0)
    exit_price: float = Field(..., gt=0)
    rationale: str

    @model_validator(mode='after')
    def validate_levels(self):
        if not (self.is_long or self.is_short):
            raise ValueError(
                f"Invalid trade levels: entry ({self.entry}) must be between "
                f"stop_loss ({self.stop_loss}) and profit_target ({self.profit_target})")
        return self

    @property
    def is_long(self) -> bool:
        """The trade profits when the price rises."""
        return self.stop_loss < self.entry < self.profit_target

    @property
    def is_short(self) -> bool:
        """The trade profits when the price falls."""
        return self.profit_target < self.entry < self.stop_loss


class AnalystReportResponse(BaseModel):
    """Full AI analyst report with outlook and trade levels."""
    summary: str
    direction: Literal["bullish", "bearish", "neutral"]
    outlook: str
    key_factors: list[str]
    risk_factors: list[str]
    recommendation: Literal["Buy", "Hold", "Sell"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    trade_levels: TradeLevelResponse

    @model_validator(mode='after')
    def levels_match_direction(self):
        if self.direction == "bullish" and not self.trade_levels.is_long:
            raise ValueError("A bullish report needs stop_loss < entry < profit_target")
        if self.direction == "bearish" and not self.trade_levels.is_short:
            raise ValueError("A bearish report needs profit_target < entry < stop_loss")
        return self
