"""
Custom text normalization and structural feature extraction for email spam detection.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"https?://\S+|www\.\S+|bit\.ly/\S+|tinyurl\.com/\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
MONEY_RE = re.compile(r"[$€£]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*\s?(?:usd|btc|eth)\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d{4,}\b")
SUSPICIOUS_TLD_RE = re.compile(r"\.(?:xyz|top|ru|biz|info|click|loan)\b", re.IGNORECASE)


def normalize_email_text(text: str) -> str:
    """Normalize URLs, emails, currency, and long numbers into canonical tokens."""
    if not text:
        return ""
    out = URL_RE.sub(" __URL__ ", text)
    out = EMAIL_RE.sub(" __EMAIL__ ", out)
    out = MONEY_RE.sub(" __MONEY__ ", out)
    out = NUMBER_RE.sub(" __NUMBER__ ", out)
    return out


class EmailStructuralFeatures(BaseEstimator, TransformerMixin):
    """Extract numeric structural & stylistic signals from raw email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for text in X:
            raw = text or ""
            length = max(len(raw), 1)
            exclamations = raw.count("!")
            questions = raw.count("?")
            upper_chars = sum(1 for c in raw if c.isupper())
            upper_ratio = upper_chars / length
            all_caps_words = len(re.findall(r"\b[A-Z]{4,}\b", raw))
            has_url = 1.0 if URL_RE.search(raw) else 0.0
            has_money = 1.0 if MONEY_RE.search(raw) else 0.0
            has_suspicious_tld = 1.0 if SUSPICIOUS_TLD_RE.search(raw) else 0.0
            digit_leet = len(re.findall(r"\b[a-zA-Z]*\d+[a-zA-Z]+\b", raw))

            feats.append([
                min(exclamations, 10) / 10.0,
                min(questions, 5) / 5.0,
                min(upper_ratio, 0.6),
                min(all_caps_words, 6) / 6.0,
                has_url,
                has_money,
                has_suspicious_tld,
                min(digit_leet, 5) / 5.0,
            ])
        return np.array(feats, dtype=np.float64)
