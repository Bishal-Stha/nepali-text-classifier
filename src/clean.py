"""Unicode normalization, Nepali punctuation handling, and script detection.

Normalization policy (documented for reproducibility):
1. Apply Unicode NFC normalization so decomposed Devanagari sequences
   (consonant + matra / nukta) collapse into canonical code points.
2. Strip invisible formatting characters (ZWSP U+200B, ZWNJ U+200C,
   word joiner U+2060, soft hyphen U+00AD, BOM U+FEFF).
3. Strip zero-width joiner (ZWJ U+200D) so orthographic variants like
   ``गर्‍यो`` and ``गर्यो`` map to the same token for classical n-grams.
4. Normalize Nepali danda (``।`` U+0964) and double danda (``॥`` U+0965)
   as sentence-boundary punctuation: replaced with a space in model input
   so words adjacent to ``।`` do not fragment into separate TF-IDF tokens.
5. Lowercase Latin characters only (Devanagari is unicameral) and collapse
   repeated whitespace.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict

# Invisible format chars to drop completely
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\u00ad\ufeff]")

# Devanagari danda / double danda and common punctuation
_DANDA_RE = re.compile(r"[।॥]+")
_MODEL_PUNCT_RE = re.compile(r"[।॥!?,.;:\"'()\[\]{}<>/\\|@#$%^&*_+=~`“”‘’–—…]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Script character ranges
# Devanagari block U+0900..U+097F excluding danda/double danda (U+0964, U+0965)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u0963\u0966-\u097f]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# Emoji / non-word symbol check (used for clean edge-case messaging)
_ALNUM_OR_DEV_RE = re.compile(r"[\u0900-\u0963\u0966-\u097fA-Za-z0-9]")

# Map Devanagari digits ०-९ to ASCII 0-9 when requested
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_unicode(text: str) -> str:
    """Apply NFC normalization and remove invisible zero-width characters."""
    if not isinstance(text, str):
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _INVISIBLE_RE.sub("", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def clean_text(text: str, normalize_digits: bool = False) -> str:
    """Normalize text for model inference while preserving Nepali words.

    Replaces danda (``।`` / ``॥``) and punctuation with spaces, lowercases
    Latin characters, keeps Devanagari combining marks intact, and collapses
    extra whitespace.
    """
    out = normalize_unicode(text)
    if not out:
        return ""
    out = _DANDA_RE.sub(" ", out)
    out = _MODEL_PUNCT_RE.sub(" ", out)
    if normalize_digits:
        out = out.translate(_DEV_DIGITS)
    out = out.lower()
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def script_stats(text: str) -> Dict[str, object]:
    """Return character counts and ratios for Devanagari vs Latin script."""
    normalized = normalize_unicode(text)
    dev_count = len(_DEVANAGARI_RE.findall(normalized))
    latin_count = len(_LATIN_RE.findall(normalized))
    total_script = dev_count + latin_count

    if total_script == 0:
        script = "other"
        dev_ratio = 0.0
        latin_ratio = 0.0
    else:
        dev_ratio = dev_count / total_script
        latin_ratio = latin_count / total_script
        if dev_count > 0 and latin_count == 0:
            script = "devanagari"
        elif latin_count > 0 and dev_count == 0:
            script = "roman"
        else:
            script = "mixed"

    return {
        "script": script,
        "devanagari_chars": dev_count,
        "latin_chars": latin_count,
        "devanagari_ratio": round(dev_ratio, 4),
        "latin_ratio": round(latin_ratio, 4),
    }


def detect_script(text: str) -> str:
    """Classify input script as 'devanagari', 'roman', 'mixed', or 'other'."""
    return str(script_stats(text)["script"])


def has_meaningful_text(text: str) -> bool:
    """Return True if input contains at least one Devanagari, Latin, or digit char."""
    normalized = normalize_unicode(text)
    return bool(_ALNUM_OR_DEV_RE.search(normalized))
