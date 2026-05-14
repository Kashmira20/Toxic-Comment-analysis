# src/utils/preprocessor.py
# Handles all text cleaning steps before model input.

import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    _NLTK_AVAILABLE = True
    _STOP_WORDS = set(stopwords.words("english"))
except ImportError:
    _NLTK_AVAILABLE = False
    _STOP_WORDS = set()

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "none"}
FILTERED_STOP_WORDS = _STOP_WORDS - NEGATION_WORDS


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """
    Full cleaning pipeline for a raw comment string.

    Steps:
      1. Lowercase
      2. Remove URLs
      3. Remove HTML tags
      4. Remove punctuation
      5. Strip extra whitespace
      6. Optionally remove stopwords (disabled by default to preserve context)

    Args:
        text: Raw input string.
        remove_stopwords: Whether to strip stopwords. Default False.

    Returns:
        Cleaned string.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation (keep spaces)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords:
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in FILTERED_STOP_WORDS]
        text = " ".join(tokens)

    return text


def batch_clean(texts: list, remove_stopwords: bool = False) -> list:
    """Apply clean_text to a list of strings."""
    return [clean_text(t, remove_stopwords) for t in texts]
