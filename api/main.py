"""
Arabic Dialect Sentiment API
FastAPI app exposing the two-stage pipeline as REST endpoints.

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ── Fix import path when running from project root ───────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.pipeline import ArabicDialectSentimentPipeline, PipelineResult
from src.preprocessor import clean, detect_script

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("arabic_dialect_api")

# ─────────────────────────────────────────────
# Global pipeline instance (loaded once on startup)
# ─────────────────────────────────────────────

_pipeline: Optional[ArabicDialectSentimentPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    logger.info("Loading Arabic Dialect + Sentiment pipeline…")
    _pipeline = ArabicDialectSentimentPipeline(apply_lexicon=True)
    logger.info("Pipeline ready ✓")
    yield
    logger.info("Shutting down…")


app = FastAPI(
    title="Arabic Dialect + Sentiment API",
    description=(
        "Two-stage Arabic NLP pipeline: dialect identification → "
        "dialect-aware sentiment analysis.\n\n"
        "Supports: Jordanian · Egyptian · Gulf · Levantine · MSA"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────

class AnalyseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1024, example="مو زين هالشي والله")
    preprocess: bool = Field(True, description="Apply Arabic text normalisation")

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class BatchAnalyseRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=50)
    preprocess: bool = True


class HealthResponse(BaseModel):
    status: str
    pipeline_loaded: bool
    version: str


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Arabic Dialect + Sentiment API — see /docs"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        pipeline_loaded=_pipeline is not None,
        version=app.version,
    )


@app.post("/analyse", tags=["Analysis"])
async def analyse(body: AnalyseRequest):
    """
    Analyse a **single** Arabic text:
    1. Detect dialect (Jordanian / Egyptian / Gulf / Levantine / MSA)
    2. Return dialect-aware sentiment (Positive / Negative / Neutral)
    """
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not loaded yet — try again in a moment")

    text = clean(body.text) if body.preprocess else body.text
    script = detect_script(text)

    if script not in ("arabic", "mixed"):
        raise HTTPException(400, f"Text appears to be '{script}' — only Arabic is supported")

    result: PipelineResult = _pipeline.predict(text)
    return result.to_dict()


@app.post("/analyse/batch", tags=["Analysis"])
async def analyse_batch(body: BatchAnalyseRequest):
    """
    Analyse a **batch** of up to 50 Arabic texts in one call.
    """
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not loaded yet")

    texts = [clean(t) if body.preprocess else t for t in body.texts]
    results = _pipeline.predict_batch(texts)
    return [r.to_dict() for r in results]


@app.get("/dialects", tags=["Meta"])
async def list_dialects():
    """List supported dialect labels and example phrases."""
    return {
        "dialects": [
            {"code": "jordanian",  "name_ar": "أردني",   "example": "شو عملت هلق؟"},
            {"code": "egyptian",   "name_ar": "مصري",    "example": "إيه ده يا عم"},
            {"code": "gulf",       "name_ar": "خليجي",   "example": "ما فيه وايد خوش"},
            {"code": "levantine",  "name_ar": "شامي",    "example": "شو هاد الحكي"},
            {"code": "msa",        "name_ar": "فصحى",    "example": "هذا أمر مهم جداً"},
            {"code": "moroccan",   "name_ar": "مغربي",   "example": "واش كاين مشكيل"},
        ]
    }