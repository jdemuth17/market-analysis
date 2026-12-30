"""AI analysis endpoints: analyst reports and trade levels."""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
from models.ai_analysis import AnalystReportResponse, TradeLevelResponse
from services.ai_report_generator import AiReportGenerator
from services.move_explainer import MoveReason, MoveRequest, explain_move
from services.news_scraper import NewsScraper
from services.ollama_client import OllamaClient
from models.sentiment import SentimentText
import asyncio
import logging

logger = logging.getLogger(__name__)
router = APIRouter()
news_scraper = NewsScraper()

NEWS_ITEMS = 20
NEWS_TIMEOUT_SECONDS = 15
MOVE_NEWS_ITEMS = 100  # feeds are not in date order and the move needs the last day or two


class AiAnalysisRequest(BaseModel):
    ticker: str
    price_history: list[dict]
    technicals: dict
    fundamentals: dict
    sentiment: dict


class BatchAiAnalysisRequest(BaseModel):
    items: list[AiAnalysisRequest]


def get_ollama_client() -> OllamaClient:
    """Dependency to get singleton OllamaClient from app.state."""
    from main import app
    return app.state.ollama_client


async def _fetch_headlines(ticker: str, items: int = NEWS_ITEMS, company: str = "") -> list[SentimentText]:
    """Recent headlines, or none: a news outage must not stop the report."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(news_scraper.fetch_news, ticker, items, company), NEWS_TIMEOUT_SECONDS)
    except Exception as e:
        logger.warning(f"No headlines for the {ticker} report: {type(e).__name__}: {e}")
        return []


@router.post("/report")
async def generate_report(request: AiAnalysisRequest, ollama: OllamaClient = Depends(get_ollama_client)) -> AnalystReportResponse:
    """Generate AI analyst report for a ticker."""
    try:
        generator = AiReportGenerator(ollama)
        report = await generator.generate_report(request, await _fetch_headlines(request.ticker))
        return report
    except Exception as e:
        logger.error(f"Failed to generate AI report for {request.ticker}: {e}")
        return {
            "error": type(e).__name__,
            "message": str(e),
            "ticker": request.ticker
        }


@router.post("/trade-levels")
async def generate_trade_levels(request: AiAnalysisRequest, ollama: OllamaClient = Depends(get_ollama_client)) -> TradeLevelResponse:
    """Generate LLM-suggested trade levels for a ticker."""
    try:
        generator = AiReportGenerator(ollama)
        report = await generator.generate_report(request, await _fetch_headlines(request.ticker))
        return report.trade_levels
    except Exception as e:
        logger.error(f"Failed to generate trade levels for {request.ticker}: {e}")
        return {
            "error": type(e).__name__,
            "message": str(e),
            "ticker": request.ticker
        }


@router.post("/batch-reports")
async def generate_batch_reports(request: BatchAiAnalysisRequest, ollama: OllamaClient = Depends(get_ollama_client)) -> list:
    """Generate AI reports for multiple tickers."""
    from config import get_settings
    settings = get_settings()
    
    if len(request.items) > settings.ai_batch_max:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(request.items)} exceeds maximum {settings.ai_batch_max}"
        )
    
    generator = AiReportGenerator(ollama)
    results = []
    all_headlines = await asyncio.gather(*(_fetch_headlines(item.ticker) for item in request.items))
    
    for item, headlines in zip(request.items, all_headlines):
        try:
            report = await generator.generate_report(item, headlines)
            results.append({
                "ticker": item.ticker,
                "success": True,
                "data": report.model_dump()
            })
        except Exception as e:
            logger.error(f"Failed to generate report for {item.ticker} in batch: {e}")
            results.append({
                "ticker": item.ticker,
                "success": False,
                "error": type(e).__name__,
                "message": str(e)
            })
    
    return results


class MoveReasonsRequest(BaseModel):
    items: list[MoveRequest]


@router.post("/move-reasons")
async def explain_moves(request: MoveReasonsRequest, ollama: OllamaClient = Depends(get_ollama_client)) -> list[MoveReason]:
    """For each stock, the headline that explains today's move, if there is one."""
    from config import get_settings
    limit = get_settings().ai_batch_max
    if len(request.items) > limit:
        raise HTTPException(status_code=400, detail=f"Batch size {len(request.items)} exceeds maximum {limit}")

    async def explain(move: MoveRequest) -> MoveReason:
        company = move.name if move.name.upper() != move.ticker.upper() else ""
        return await explain_move(ollama, move, await _fetch_headlines(move.ticker, MOVE_NEWS_ITEMS, company))

    return list(await asyncio.gather(*(explain(move) for move in request.items)))
