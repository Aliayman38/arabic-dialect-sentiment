"""
Unit tests for the Arabic Dialect + Sentiment Pipeline
Run with:  pytest tests/ -v
"""

import pytest
from src.preprocessor import clean, detect_script
from src.pipeline import (
    ArabicDialectSentimentPipeline,
    Dialect,
    Sentiment,
    DIALECT_LEXICONS,
)


# ─────────────────────────────────────────────
# Preprocessor Tests
# ─────────────────────────────────────────────

class TestPreprocessor:

    def test_removes_urls(self):
        text = "تابع الرابط https://example.com للمزيد"
        assert "https" not in clean(text)

    def test_removes_mentions(self):
        text = "@ahmad شكراً جزيلاً"
        assert "@" not in clean(text)

    def test_expands_hashtags(self):
        text = "#الأردن بلد جميل"
        result = clean(text)
        assert "#" not in result
        assert "الاردن" in result or "الأردن" in result

    def test_removes_diacritics(self):
        text = "مَرْحَبَاً"
        result = clean(text)
        assert result == "مرحبا"

    def test_normalises_alef(self):
        text = "أهلاً وإبراهيم وآسيا"
        result = clean(text, normalise_letters=True)
        for char in "أإآ":
            assert char not in result

    def test_reduces_repetition(self):
        text = "حلوووووو كتيرررر"
        result = clean(text)
        assert "ووو" not in result

    def test_detect_script_arabic(self):
        assert detect_script("مرحبا كيف حالك") == "arabic"

    def test_detect_script_latin(self):
        assert detect_script("hello world") == "latin"

    def test_detect_script_mixed(self):
        assert detect_script("keef halak مرحبا") == "mixed"


# ─────────────────────────────────────────────
# Lexicon Tests (no model needed)
# ─────────────────────────────────────────────

class TestLexicons:

    def test_gulf_negative(self):
        lexicon = DIALECT_LEXICONS[Dialect.GULF]
        assert "مو زين" in lexicon
        assert lexicon["مو زين"] == Sentiment.NEGATIVE

    def test_gulf_positive(self):
        lexicon = DIALECT_LEXICONS[Dialect.GULF]
        assert lexicon["زين"] == Sentiment.POSITIVE

    def test_jordanian_positive(self):
        lexicon = DIALECT_LEXICONS[Dialect.JORDANIAN]
        assert lexicon["منيح"] == Sentiment.POSITIVE

    def test_egyptian_negative(self):
        lexicon = DIALECT_LEXICONS[Dialect.EGYPTIAN]
        assert lexicon["مش كويس"] == Sentiment.NEGATIVE

    def test_all_dialects_covered(self):
        important = [Dialect.GULF, Dialect.JORDANIAN, Dialect.EGYPTIAN, Dialect.LEVANTINE]
        for d in important:
            assert d in DIALECT_LEXICONS, f"Missing lexicon for {d}"
            assert len(DIALECT_LEXICONS[d]) >= 5, f"Too few entries for {d}"


# ─────────────────────────────────────────────
# Pipeline Integration (mocked / smoke tests)
# ─────────────────────────────────────────────

class TestPipelineResult:
    """Test PipelineResult.to_dict() without loading real models."""

    def test_to_dict_structure(self):
        from src.pipeline import PipelineResult, DialectResult, SentimentResult

        result = PipelineResult(
            text="مو زين",
            dialect=DialectResult(
                dialect=Dialect.GULF,
                confidence=0.92,
                scores={"gulf": 0.92, "msa": 0.08},
            ),
            sentiment=SentimentResult(
                sentiment=Sentiment.NEGATIVE,
                confidence=0.95,
                scores={"negative": 0.95},
                dialect_adjusted=True,
            ),
            processing_time_ms=12.5,
        )

        d = result.to_dict()
        assert d["dialect"]["label"] == "gulf"
        assert d["sentiment"]["label"] == "negative"
        assert d["sentiment"]["dialect_adjusted"] is True
        assert d["processing_time_ms"] == 12.5


# ─────────────────────────────────────────────
# Lexicon-based pipeline test (no GPU needed)
# ─────────────────────────────────────────────

@pytest.mark.skipif(
    True,  # Set False to test full model loading
    reason="Skipped by default — requires model download"
)
class TestFullPipeline:

    @pytest.fixture(scope="class")
    def pipe(self):
        return ArabicDialectSentimentPipeline(apply_lexicon=True)

    def test_gulf_negative(self, pipe):
        result = pipe.predict("مو زين هالشي")
        assert result.sentiment.sentiment == Sentiment.NEGATIVE

    def test_egyptian_positive(self, pipe):
        result = pipe.predict("كويس جداً والله")
        assert result.sentiment.sentiment == Sentiment.POSITIVE

    def test_returns_dialect(self, pipe):
        result = pipe.predict("شو هاد الحكي")
        assert result.dialect.dialect in list(Dialect)
        assert 0.0 <= result.dialect.confidence <= 1.0