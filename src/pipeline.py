"""
Arabic Dialect Identification + Sentiment Analysis Pipeline
============================================================
A two-stage NLP pipeline that:
  1. Identifies the Arabic dialect (Jordanian, Egyptian, Gulf, Levantine, MSA)
  2. Performs dialect-aware sentiment analysis

Author: Built with AraBERT / CAMeL-BERT
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

import torch
from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

class Dialect(str, Enum):
    JORDANIAN  = "jordanian"
    EGYPTIAN   = "egyptian"
    GULF       = "gulf"
    LEVANTINE  = "levantine"   # Syrian / Lebanese / Palestinian
    MSA        = "msa"         # Modern Standard Arabic
    MOROCCAN   = "moroccan"
    UNKNOWN    = "unknown"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL  = "neutral"
    MIXED    = "mixed"


@dataclass
class DialectResult:
    dialect: Dialect
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class SentimentResult:
    sentiment: Sentiment
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    dialect_adjusted: bool = False   # True if dialect-specific rules were applied


@dataclass
class PipelineResult:
    text: str
    dialect: DialectResult
    sentiment: SentimentResult
    processing_time_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "dialect": {
                "label": self.dialect.dialect.value,
                "confidence": round(self.dialect.confidence, 4),
                "scores": {k: round(v, 4) for k, v in self.dialect.scores.items()},
            },
            "sentiment": {
                "label": self.sentiment.sentiment.value,
                "confidence": round(self.sentiment.confidence, 4),
                "scores": {k: round(v, 4) for k, v in self.sentiment.scores.items()},
                "dialect_adjusted": self.sentiment.dialect_adjusted,
            },
            "processing_time_ms": round(self.processing_time_ms, 2),
        }


# ─────────────────────────────────────────────
# Dialect-Specific Lexicons  (hand-crafted seeds)
# ─────────────────────────────────────────────

DIALECT_LEXICONS: dict[Dialect, dict[str, Sentiment]] = {
    Dialect.GULF: {
        "مو زين":     Sentiment.NEGATIVE,
        "زين":        Sentiment.POSITIVE,
        "خوش":        Sentiment.POSITIVE,
        "ما يصير":    Sentiment.NEGATIVE,
        "يهبل":       Sentiment.POSITIVE,
        "وايد":       Sentiment.POSITIVE,  # very / a lot
        "حيل":        Sentiment.POSITIVE,  # very (Emirati)
        "كذاب":       Sentiment.NEGATIVE,
    },
    Dialect.JORDANIAN: {
        "هيك":        Sentiment.NEUTRAL,
        "يسلم":       Sentiment.POSITIVE,
        "منيح":       Sentiment.POSITIVE,
        "مش منيح":    Sentiment.NEGATIVE,
        "كتير":       Sentiment.POSITIVE,
        "ما بدي":     Sentiment.NEGATIVE,
        "بدي":        Sentiment.POSITIVE,
        "بلا":        Sentiment.NEGATIVE,
        "عنجد":       Sentiment.POSITIVE,  # intensifier
    },
    Dialect.EGYPTIAN: {
        "كويس":       Sentiment.POSITIVE,
        "مش كويس":    Sentiment.NEGATIVE,
        "عظيم":       Sentiment.POSITIVE,
        "زفت":        Sentiment.NEGATIVE,
        "تمام":       Sentiment.POSITIVE,
        "أيوه":       Sentiment.POSITIVE,
        "لأ":         Sentiment.NEGATIVE,
        "يعني":       Sentiment.NEUTRAL,
    },
    Dialect.LEVANTINE: {
        "مش كويس":    Sentiment.NEGATIVE,
        "منيح":       Sentiment.POSITIVE,
        "مو منيح":    Sentiment.NEGATIVE,
        "كتير حلو":   Sentiment.POSITIVE,
        "ما في":      Sentiment.NEGATIVE,
        "شو هيدا":    Sentiment.NEGATIVE,
        "هلق":        Sentiment.NEUTRAL,
    },
}


# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

DIALECT_MODELS = {
    "primary":   "CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-twitter",
    "fallback":  "CAMeL-Lab/bert-base-arabic-camelbert-mix",
}

SENTIMENT_MODELS = {
    "primary":   "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment",
    "arabert":   "aubmindlab/bert-base-arabertv02-twitter",
    "fallback":  "aubmindlab/bert-base-arabertv02",
}

# Mapping from model label → Dialect enum
CAMEL_LABEL_MAP: dict[str, Dialect] = {
    "JOR": Dialect.JORDANIAN,
    "EGY": Dialect.EGYPTIAN,
    "GLF": Dialect.GULF,
    "NOR": Dialect.LEVANTINE,  # Northern Levantine (Syria/Lebanon)
    "SOU": Dialect.LEVANTINE,  # Southern Levantine (Jordan/Palestine)
    "MSA": Dialect.MSA,
    "MGH": Dialect.MOROCCAN,
}


# ─────────────────────────────────────────────
# Core Pipeline
# ─────────────────────────────────────────────

class ArabicDialectSentimentPipeline:
    """
    Two-stage Arabic NLP pipeline:
      Stage 1 → Dialect Identification
      Stage 2 → Dialect-aware Sentiment Analysis
    """

    def __init__(
        self,
        dialect_model: str = DIALECT_MODELS["primary"],
        sentiment_model: str = SENTIMENT_MODELS["primary"],
        device: int = -1,  # -1 = CPU, 0 = first GPU
        apply_lexicon: bool = True,
    ):
        self.device = device
        self.apply_lexicon = apply_lexicon
        self._dialect_pipe  = None
        self._sentiment_pipe = None

        logger.info("Loading dialect model: %s", dialect_model)
        self._load_dialect_model(dialect_model)

        logger.info("Loading sentiment model: %s", sentiment_model)
        self._load_sentiment_model(sentiment_model)

    # ── Loaders ───────────────────────────────

    def _load_dialect_model(self, model_name: str) -> None:
        try:
            self._dialect_pipe = hf_pipeline(
                "text-classification",
                model=model_name,
                tokenizer=model_name,
                device=self.device,
                return_all_scores=True,
                truncation=True,
                max_length=128,
            )
        except Exception as e:
            logger.warning("Primary dialect model failed (%s), using fallback", e)
            self._dialect_model_fallback = True

    def _load_sentiment_model(self, model_name: str) -> None:
        try:
            self._sentiment_pipe = hf_pipeline(
                "text-classification",
                model=model_name,
                tokenizer=model_name,
                device=self.device,
                return_all_scores=True,
                truncation=True,
                max_length=128,
            )
        except Exception as e:
            logger.warning("Primary sentiment model failed (%s)", e)

    # ── Public API ────────────────────────────

    def predict(self, text: str) -> PipelineResult:
        import time
        t0 = time.perf_counter()

        dialect_result  = self._predict_dialect(text)
        sentiment_result = self._predict_sentiment(text, dialect_result.dialect)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return PipelineResult(
            text=text,
            dialect=dialect_result,
            sentiment=sentiment_result,
            processing_time_ms=elapsed_ms,
        )

    def predict_batch(self, texts: list[str]) -> list[PipelineResult]:
        return [self.predict(t) for t in texts]

    # ── Stage 1: Dialect ──────────────────────

    def _predict_dialect(self, text: str) -> DialectResult:
        if self._dialect_pipe is None:
            return DialectResult(dialect=Dialect.UNKNOWN, confidence=0.0)

        raw = self._dialect_pipe(text)[0]           # list of {label, score}
        scores_raw = {item["label"]: item["score"] for item in raw}

        # Aggregate fine-grained labels → our Dialect enum
        agg: dict[Dialect, float] = {}
        for label, score in scores_raw.items():
            d = CAMEL_LABEL_MAP.get(label.upper(), Dialect.UNKNOWN)
            agg[d] = agg.get(d, 0.0) + score

        best = max(agg, key=agg.get)
        return DialectResult(
            dialect=best,
            confidence=agg[best],
            scores={k.value: v for k, v in agg.items()},
        )

    # ── Stage 2: Sentiment ────────────────────

    def _predict_sentiment(self, text: str, dialect: Dialect) -> SentimentResult:
        # Step A: check dialect-specific lexicon first
        if self.apply_lexicon:
            lexicon_result = self._lexicon_lookup(text, dialect)
            if lexicon_result is not None:
                return lexicon_result

        # Step B: neural model
        if self._sentiment_pipe is None:
            return SentimentResult(sentiment=Sentiment.NEUTRAL, confidence=0.0)

        raw = self._sentiment_pipe(text)[0]
        scores_raw = {item["label"].lower(): item["score"] for item in raw}

        # Normalise label names
        normalised = self._normalise_sentiment_labels(scores_raw)
        best_label = max(normalised, key=normalised.get)

        return SentimentResult(
            sentiment=Sentiment(best_label),
            confidence=normalised[best_label],
            scores=normalised,
            dialect_adjusted=False,
        )

    def _lexicon_lookup(self, text: str, dialect: Dialect) -> Optional[SentimentResult]:
        """Check multi-word expressions from dialect lexicon."""
        lexicon = DIALECT_LEXICONS.get(dialect, {})
        text_lower = text.lower()
        for phrase, sentiment in sorted(lexicon.items(), key=lambda x: -len(x[0])):
            if phrase in text_lower:
                return SentimentResult(
                    sentiment=sentiment,
                    confidence=0.95,
                    scores={sentiment.value: 0.95},
                    dialect_adjusted=True,
                )
        return None

    @staticmethod
    def _normalise_sentiment_labels(raw: dict[str, float]) -> dict[str, float]:
        mapping = {
            "pos": "positive", "positive": "positive", "1": "positive",
            "neg": "negative", "negative": "negative", "0": "negative",
            "neu": "neutral",  "neutral":  "neutral",  "2": "neutral",
        }
        out: dict[str, float] = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        for label, score in raw.items():
            key = mapping.get(label.lower())
            if key:
                out[key] = max(out[key], score)
        return out