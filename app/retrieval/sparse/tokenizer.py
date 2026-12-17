"""
Tokenizer for BM25.

    NFKC-normalise and lowercase
    -> split into words and numbers   ("HbA1c ≥7.0%," -> hba1c, 7.0)
    -> drop English function words     (what, is, the, of, ...)
    -> Snowball (Porter2) stem          (screening, screened -> screen)

Each step was measured on the eval set (BM25 only, 124 answerable
questions, section-aware chunks); recall@5 went from 0.556 to 0.665:

    lower().split()          0.556   punctuation stays attached: "diabetes," != "diabetes"
    + word/number regex      0.585
    + stopwords              0.649   question words no longer match every chunk
    + stemming               0.665   paraphrased questions gain most

Numbers keep their decimal point ("7.0", "0.6") so dosages and
thresholds stay one token. Hyphenated and slashed terms split into
parts ("self-management" -> self, manag), so they match either spelling.
Alphanumeric terms stay whole ("a1c", "hba1c", "egfr").
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import snowballstemmer

# Bump whenever tokenize() changes behaviour. Stored with the index so a
# run can say which tokenizer produced its BM25 scores.
TOKENIZER_VERSION = "nfkc-regex-stop-snowball-v2"

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W_]+")

# Function words only. Domain words ("patient", "diabetes") are left to
# IDF: they are frequent here but still discriminate between documents.
STOPWORDS = frozenset(
    """
    a about after all also an and any are as at be been before being between both
    but by can could did do does doing during each few for from further had has
    have having here how i if in into is it its just like many may might more most
    much must my no nor not of on only or other our over same should so some such
    than that the their them then there these they this those through to under
    until up very was we were what when where which while who whom why will with
    would you your
    """.split()
)

_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=65536)
def _stem(word: str) -> str:
    # Digits are left alone ("7.0", "2016"); the stemmer is only for words.
    return word if word[0].isdigit() else _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    """Tokens for BM25 indexing and querying (same function for both)."""
    words = _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())
    return [_stem(w) for w in words if w not in STOPWORDS]
