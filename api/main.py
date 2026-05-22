"""
Arabic Dialect Sentiment API (Updated for Multi-Task Model)
===========================================================
Exposes the fine-tuned Multi-Task AraBERT model via REST endpoints.

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional, List, Dict

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

# إصلاح مسارات الاستدعاء عند التشغيل من المجلد الجذري للمشروع
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocessor import clean, detect_script
from training.train import MultiTaskArabicModel, DIALECT_LABELS, SENTIMENT_LABELS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("arabic_dialect_api")

# ──────────────────────────────────────────────────────────
# الروابط والمفاتيح المتوافقة مع واجهة المستخدم (UI Mapping)
# ──────────────────────────────────────────────────────────
MODEL_PATH = "./models/multitask_v2"

# تحويل رموز الداتا سيت إلى كلمات برمجية مفهومة للواجهة الأمامية
UI_DIALECT_MAP = {
    'EGY': 'egyptian',
    'GLF': 'gulf',
    'LAV': 'levantine',  # يغطي الشامي والأردني في الواجهة
    'MSA': 'msa',
    'NOR': 'moroccan'
}

# ──────────────────────────────────────────────────────────
# فئة الاستدلال وبناء التوقعات (Inference Engine)
# ──────────────────────────────────────────────────────────
class MultiTaskPredictor:
    def __init__(self, model_dir: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Multi-Task Model on device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = MultiTaskArabicModel(
            base_model="aubmindlab/bert-base-arabertv02-twitter",
            n_dialects=len(DIALECT_LABELS),
            n_sentiments=len(SENTIMENT_LABELS)
        )
        
        # تحميل الأوزان المدربة
        state_dict = torch.load(f"{model_dir}/model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Multi-Task Model loaded successfully ✓")

    def predict(self, text: str) -> Dict:
        start_time = time.time()
        
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding=True, max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            dialect_logits = self.model(**inputs, task="dialect")
            sentiment_logits = self.model(**inputs, task="sentiment")
            
            # حساب الاحتمالات عبر Softmax لملء الرسوم البيانية في الـ UI
            dialect_probs = F.softmax(dialect_logits, dim=-1).cpu().numpy()[0]
            sentiment_probs = F.softmax(sentiment_logits, dim=-1).cpu().numpy()[0]
            
        # تحديد الفئات الأعلى كفاءة
        pred_dial_idx = dialect_probs.argmax()
        pred_sent_idx = sentiment_probs.argmax()
        
        raw_dial_label = DIALECT_LABELS[pred_dial_idx]
        ui_dial_label = UI_DIALECT_MAP.get(raw_dial_label, "unknown")
        ui_sent_label = SENTIMENT_LABELS[pred_sent_idx]

        # بناء هيكل توزيSub-scores للتوافق التام مع واجهة index.html
        dialect_scores = {UI_DIALECT_MAP[l]: float(p) for l, p in zip(DIALECT_LABELS, dialect_probs)}
        
        # الواجهة تتوقع 3 فئات للمشاعر (إيجابي، سلبي، محايد)، نقوم بملء المحايد بـ 0 لكون النموذج الحالي ثنائي
        sentiment_scores = {
            "positive": float(sentiment_probs[0]),
            "negative": float(sentiment_probs[1]),
            "neutral": 0.0
        }

        duration_ms = (time.time() - start_time) * 1000

        return {
            "text": text,
            "dialect": {
                "dialect": ui_dial_label,
                "confidence": float(dialect_probs[pred_dial_idx]),
                "scores": dialect_scores
            },
            "sentiment": {
                "sentiment": ui_sent_label,
                "confidence": float(sentiment_probs[pred_sent_idx]),
                "scores": sentiment_scores,
                "dialect_adjusted": False
            },
            "processing_time_ms": duration_ms
        }

# ──────────────────────────────────────────────────────────
# إعداد خادم FastAPI والـ Endpoints
# ──────────────────────────────────────────────────────────
_predictor: Optional[MultiTaskPredictor] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    # تحميل النموذج مرة واحدة عند إقلاع السيرفر وتخزينه في الذاكرة
    _predictor = MultiTaskPredictor(MODEL_PATH)
    yield
    logger.info("Shutting down Server…")

app = FastAPI(
    title="Arabic Multi-Task Dialect + Sentiment API",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyseRequest(BaseModel):
    text: str = Field(..., example="شو هالحكي الفاضي يا زلمة")
    preprocess: bool = True

class BatchAnalyseRequest(BaseModel):
    texts: List[str] = Field(..., example=["جرب هالجملة", "ده كلام جميل"])
    preprocess: bool = True

@app.post("/analyse", tags=["Analysis"])
async def analyse_text(body: AnalyseRequest):
    if _predictor is None:
        raise HTTPException(503, "Model not loaded yet — try again in a moment")

    text = clean(body.text) if body.preprocess else body.text
    script = detect_script(text)

    if script not in ("arabic", "mixed"):
        raise HTTPException(400, f"Text script '{script}' not supported. Please use Arabic.")

    return _predictor.predict(text)

@app.post("/analyse/batch", tags=["Analysis"])
async def analyse_batch(body: BatchAnalyseRequest):
    if _predictor is None:
        raise HTTPException(503, "Model not loaded yet")

    results = []
    for t in body.texts:
        text = clean(t) if body.preprocess else t
        results.append(_predictor.predict(text))
    return results

@app.get("/dialects", tags=["Meta"])
async def list_dialects():
    return {
        "dialects": [
            {"code": "levantine", "name_ar": "شامي / أردني", "example": "شو بدك هسا؟"},
            {"code": "egyptian",  "name_ar": "مصري",        "example": "إيه ده يا عم"},
            {"code": "gulf",      "name_ar": "خليجي",       "example": "وش صار وايد زين"},
            {"code": "msa",       "name_ar": "فصحى",        "example": "هذا بيان للناس"},
            {"code": "moroccan",  "name_ar": "مغاربي",      "example": "بزاف بالزاف عيان"}
        ]
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "multitask_v2"}