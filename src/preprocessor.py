"""
Arabic Text Preprocessor
Handles normalisation specific to dialectal Arabic tweets / social media.
"""

import re
import unicodedata


# Arabic Unicode ranges
ARABIC_CHARS   = r'\u0600-\u06FF'
ARABIC_EXTENDED = r'\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF'

# Characters to strip
DIACRITICS = re.compile(r'[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]')
TATWEEL    = re.compile(r'\u0640+')          # kashida / tatweel
PUNCTUATION = re.compile(r'[^\w\s\u0600-\u06FF\u0750-\u077F]')
REPEATED_CHARS = re.compile(r'(.)\1{2,}')   # اهلاااا → اهلا
URLS       = re.compile(r'https?://\S+|www\.\S+')
MENTIONS   = re.compile(r'@\w+')
HASHTAGS   = re.compile(r'#(\w+)')           # keep word, drop #
EMOJIS     = re.compile(
    "[\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251]+",
    flags=re.UNICODE,
)

# Letter normalisation map  (alef variants → bare alef, etc.)
NORM_MAP = str.maketrans({
    'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا',
    'ة': 'ه',
    'ى': 'ي',
    'ؤ': 'و',
    'ئ': 'ي',
})


def clean(
    text: str,
    *,
    remove_diacritics: bool = True,
    normalise_letters: bool = True,
    remove_urls: bool = True,
    remove_mentions: bool = True,
    expand_hashtags: bool = True,
    remove_emojis: bool = True,
    reduce_repetition: bool = True,
    remove_latin: bool = False,
    max_length: int = 512,
) -> str:
    """Full preprocessing pipeline for Arabic social media text."""

    if remove_urls:
        text = URLS.sub(' ', text)
    if remove_mentions:
        text = MENTIONS.sub(' ', text)
    if expand_hashtags:
        text = HASHTAGS.sub(r'\1 ', text)
    if remove_emojis:
        text = EMOJIS.sub(' ', text)

    # Unicode normalise (NFKC)
    text = unicodedata.normalize('NFKC', text)

    if remove_diacritics:
        text = DIACRITICS.sub('', text)

    text = TATWEEL.sub('', text)              # Remove kashida

    if normalise_letters:
        text = text.translate(NORM_MAP)

    if reduce_repetition:
        text = REPEATED_CHARS.sub(r'\1\1', text)  # keep max 2 repetitions

    if remove_latin:
        text = re.sub(r'[a-zA-Z]+', ' ', text)

    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text[:max_length]


def detect_script(text: str) -> str:
    """Quick heuristic: 'arabic', 'latin', or 'mixed'."""
    arabic_count = len(re.findall(rf'[{ARABIC_CHARS}]', text))
    latin_count  = len(re.findall(r'[a-zA-Z]', text))
    total = arabic_count + latin_count
    if total == 0:
        return 'unknown'
    ratio = arabic_count / total
    if ratio > 0.8:
        return 'arabic'
    if ratio < 0.2:
        return 'latin'
    return 'mixed'   # Arabizi / code-switching