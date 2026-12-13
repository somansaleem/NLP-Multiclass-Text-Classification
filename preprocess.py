"""Shared text preprocessing. Used by train.py AND app.py so both behave identically."""
import re

_NON_LETTERS = re.compile(r"[^a-z\u00c0-\u024f\s]")   # keep letters (incl. accents like jalape\u00f1o)
_SPACES = re.compile(r"\s+")


def ingredients_to_text(ingredients):
    """Join a list of ingredient strings into one document."""
    return " ".join(str(i) for i in ingredients)


def clean_text(text):
    """Lowercase, drop digits/punctuation/symbols, collapse whitespace.

    Stopwords are NOT removed and no stemming is used: ingredient names such as
    'cream of tartar' or 'half and half' lose meaning without them, and the
    n-gram TF-IDF already down-weights very common words.
    """
    text = str(text).lower()
    text = _NON_LETTERS.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
