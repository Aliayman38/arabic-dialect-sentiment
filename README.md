# Arabic Dialect Sentiment Pipeline

> **A production-ready NLP system** that simultaneously identifies the Arabic dialect of a text (Levantine, Egyptian, Gulf, MSA, Moroccan) and performs dialect-aware sentiment analysis.

Standard Arabic sentiment models often fail on dialectal text because they are trained on Modern Standard Arabic (MSA), leading to misclassifications of dialectal negation and idiomatic expressions (e.g., "مو زين" in Gulf vs. "مش كويس" in Levantine). This project addresses that gap utilizing a **Multi-Task Learning (MTL)** approach.

---

## Architecture

Instead of running two separate heavy models, this system utilizes a single shared Transformer encoder with two classification heads. This multi-task architecture allows the model to share linguistic representations, improving sentiment accuracy based on dialectal context.

```text
Input Text
    │
    ▼
[Preprocessor]          ← Normalises alef variants, diacritics, hashtags, URLs
    │
    ▼
[Shared Encoder]        ← AraBERT backbone (aubmindlab/bert-base-arabertv02-twitter)
    │
    ├──► [Dialect Head]   → Egyptian / Gulf / Levantine / MSA / Moroccan
    │
    └──► [Sentiment Head] → Positive / Negative
    │
    ▼
PipelineResult (dialect, sentiment, confidence scores, timing)
```

---

## Datasets

The model was fine-tuned to handle real-world social media text using the following datasets:

| Dataset | Task | Size | Focus |
|---------|------|------|-------|
| `drelhaj/Arabic-Dialects` | Dialect ID | ~10K texts | 5 distinct regional variants |
| `komari6/ajgt_twitter_ar` | Sentiment | 1.8K tweets | Jordanian/Levantine focus |
| `arbml/QADI` *(Optional)* | Dialect ID | ~540K tweets | 18 Country-level dialects |

---

## Project Structure

```
arabic-dialect-sentiment/
├── src/
│   ├── inference.py        # Multi-task predictor class
│   ├── preprocessor.py     # Arabic text normalisation
│   └── __init__.py
├── api/
│   └── main.py             # FastAPI REST API
├── training/
│   └── train.py            # Multi-task fine-tuning script
├── demo/
│   └── index.html          # Interactive web demo (RTL, dark UI)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
git clone https://github.com/Aliayman38/arabic-dialect-sentiment
cd arabic-dialect-sentiment
pip install -r requirements.txt
```

### 2. Run the API

Ensure your trained model weights (`model.pt`) are placed in `./models/multitask_v2`.

```bash
uvicorn api.main:app --reload --port 8000
```

### 3. Try it via cURL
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
    "dialect": "gulf",
    "confidence": 0.8705,
    "scores": {
      "egyptian": 0.021,
      "gulf": 0.8705,
      "levantine": 0.048,
      "msa": 0.040,
      "moroccan": 0.0205
    }
  },
  "sentiment": {
    "sentiment": "negative",
    "confidence": 0.953,
    "scores": {
      "positive": 0.047,
      "negative": 0.953,
      "neutral": 0.0
    },
    "dialect_adjusted": false
  },
  "processing_time_ms": 42.3
}
```

### 4. Open the Web Demo

Simply open `demo/index.html` in any modern web browser to use the interactive interface.

---

## Training

To fine-tune the multi-task model on your own hardware or Google Colab:

```bash
python -m training.train \
  --dialect_dataset  drelhaj/Arabic-Dialects \
  --sentiment_dataset komari6/ajgt_twitter_ar \
  --base_model       aubmindlab/bert-base-arabertv02-twitter \
  --output_dir       ./models/multitask_v2 \
  --epochs           5 \
  --batch_size       32
```

After each epoch the script reports macro-F1 on validation data, then once on the test split at the end. AJGT ships without evaluation splits, so 10% is held out for validation and 10% for testing.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Pipeline status and model version |
| `POST` | `/analyse` | Analyse a single Arabic text |
| `POST` | `/analyse/batch` | Batch analysis (array of texts) |
| `GET` | `/dialects` | Supported dialects list and examples |
| `GET` | `/docs` | Interactive Swagger UI for testing |

---

## Background & Technical Decisions

**Multi-task Learning (MTL):** Using a shared encoder captures cross-task features. For example, learning the Gulf negation marker "مو" aids both dialect identification and sentiment classification.

**Jordanian / Levantine Focus:** Built on a foundation of research in Arabic Speech Emotion Recognition (SER), specifically targeting Jordanian dialects. Incorporating the AJGT (Arabic Jordanian General Tweets) dataset provides highly accurate sentiment mapping tailored for Levantine NLP and AI engineering workflows.

---

## License

MIT
