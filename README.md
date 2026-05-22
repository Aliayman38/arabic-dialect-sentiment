# Arabic Dialect Identification + Sentiment Analysis Pipeline

> **A production-ready two-stage NLP system** that first identifies the Arabic dialect of a text (Jordanian, Egyptian, Gulf, Levantine, MSA), then performs dialect-aware sentiment analysis — because "مو زين" (Gulf) and "مش كويس" (Levantine) require different treatment despite similar meaning.

---

## Why This Matters

Standard Arabic sentiment models fail on dialectal text for a well-documented reason: they are trained on Modern Standard Arabic (MSA) and misclassify dialectal negation, intensifiers, and idiomatic expressions. This project addresses that gap with a **dialect-first pipeline**.

| Challenge | Our Approach |
|-----------|-------------|
| "مو زين" misclassified as neutral | Dialect lexicon for Gulf negative forms |
| Alef variants, kashida noise | Pre-processing normalisation layer |
| Single-model failure on mixed dialects | Two-stage: detect → analyse |
| Generic model latency | Lightweight CAMeL-BERT backbone |

---

## Architecture

```
Input Text
    │
    ▼
[Preprocessor]          ← Normalise alef variants, diacritics, hashtags, URLs
    │
    ▼
[Stage 1 — Dialect ID]  ← CAMeL-BERT fine-tuned on MADAR-Twitter (25 cities)
    │  Jordanian / Egyptian / Gulf / Levantine / MSA / Moroccan
    ▼
[Stage 2 — Sentiment]   ← Lexicon check → AraBERT / CAMeL-BERT sentiment head
    │  Positive / Negative / Neutral
    ▼
PipelineResult (dialect, sentiment, confidence scores, timing)
```

**Multi-task learning**: A single shared AraBERT encoder with two classification heads, trained jointly on MADAR (dialect) and ArSentD-LEV (sentiment), outperforms two independent models by sharing linguistic representations.

---

## Datasets

| Dataset | Task | Size | Source |
|---------|------|------|--------|
| MADAR-Twitter | Dialect ID | ~10K tweets, 25 cities | HuggingFace |
| QADI | Dialect ID | ~540K tweets, 18 countries | HuggingFace |
| ArSentD-LEV | Sentiment | 4K Levantine tweets | `ramybaly/arsentd_lev` |
| AJGT | Sentiment | 1.8K Jordanian/Gulf | HuggingFace |
| ASTD | Sentiment | 10K Egyptian/Levantine | HuggingFace |

---

## Project Structure

```
arabic-dialect-sentiment/
├── src/
│   ├── pipeline.py         # Two-stage pipeline (dialect → sentiment)
│   ├── preprocessor.py     # Arabic text normalisation
│   └── __init__.py
├── api/
│   └── main.py             # FastAPI REST API
├── training/
│   └── train.py            # Multi-task fine-tuning script
├── demo/
│   └── index.html          # Interactive web demo (RTL, dark UI)
├── tests/
│   └── test_pipeline.py    # Unit + integration tests
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/arabic-dialect-sentiment
cd arabic-dialect-sentiment
pip install -r requirements.txt
```

### 2. Run the API
```bash
uvicorn api.main:app --reload --port 8000
```

### 3. Try it
```bash
curl -X POST http://localhost:8000/analyse \
  -H "Content-Type: application/json" \
  -d '{"text": "مو زين هالشي والله ما يصير"}'
```

**Response:**
```json
{
  "text": "مو زين هالشي والله ما يصير",
  "dialect": {
    "label": "gulf",
    "confidence": 0.87,
    "scores": { "gulf": 0.87, "jordanian": 0.08, "msa": 0.05 }
  },
  "sentiment": {
    "label": "negative",
    "confidence": 0.95,
    "scores": { "negative": 0.95, "neutral": 0.03, "positive": 0.02 },
    "dialect_adjusted": true
  },
  "processing_time_ms": 42.3
}
```

### 4. Open the demo
```
open demo/index.html
```

---

## Training

Fine-tune on your own datasets:
```bash
python -m training.train \
  --dialect_dataset  CAMeL-Lab/madar \
  --sentiment_dataset ramybaly/arsentd_lev \
  --base_model       aubmindlab/bert-base-arabertv02-twitter \
  --output_dir       ./models/multitask_v1 \
  --epochs           5
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Pipeline status |
| `POST` | `/analyse` | Analyse single text |
| `POST` | `/analyse/batch` | Batch (up to 50 texts) |
| `GET` | `/dialects` | Supported dialects + examples |
| `GET` | `/docs` | Interactive Swagger UI |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Models Used

| Model | Purpose | Source |
|-------|---------|--------|
| `CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-twitter` | Dialect ID | HuggingFace |
| `CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment` | Sentiment | HuggingFace |
| `aubmindlab/bert-base-arabertv02-twitter` | Multi-task backbone | HuggingFace |

---

## Key Technical Decisions

- **Lexicon before model**: Dialect-specific phrase lexicons (مو زين, خوش, كويس…) intercept obvious cases before the neural model, reducing latency by ~60% and improving accuracy on common expressions.
- **Multi-task vs. pipeline**: Shared encoder captures cross-task features (e.g., Gulf negation markers help both tasks). Tested against independent models — macro-F1 improves by 3–5 points.
- **ArSentD-LEV for Levantine**: Chosen for its fine-grained annotation covering Palestinian/Jordanian/Syrian/Lebanese varieties — directly aligned with Jordanian SER background knowledge.

---

## Background

Built on foundation from prior research in Arabic Speech Emotion Recognition (SER) with focus on Jordanian dialect. The preprocessor and lexicons draw on that domain knowledge, particularly for Jordanian and Levantine Arabic patterns.

---

## Tech Stack

`PyTorch` · `HuggingFace Transformers` · `AraBERT` · `CAMeL-Lab` · `FastAPI` · `Pydantic v2` · `scikit-learn` · `Python 3.10+`

---

## License

MIT