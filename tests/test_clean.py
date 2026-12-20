"""Tests for Unicode NFC normalization, Nepali punctuation, and script detection."""

import unicodedata

from src.clean import clean_text, detect_script, has_meaningful_text, normalize_unicode, script_stats


def test_nfc_normalization_and_zwj_stripping():
    # Decomposed string + ZWSP + ZWNJ + ZWJ conjunct variant
    variant_with_zwj = "नेपाल\u200bले जित हासिल गर्\u200dयो\u200c।"
    variant_plain = "नेपालले जित हासिल गर्यो।"
    assert normalize_unicode(variant_with_zwj) == unicodedata.normalize("NFC", variant_plain)
    assert clean_text(variant_with_zwj) == clean_text(variant_plain)


def test_danda_and_punctuation_policy():
    text = "आजको मौसम राम्रो छ। घाम लाग्यो॥ एकदम रमाइलो!"
    cleaned = clean_text(text)
    assert "।" not in cleaned
    assert "॥" not in cleaned
    assert "!" not in cleaned
    assert cleaned.split() == ["आजको", "मौसम", "राम्रो", "छ", "घाम", "लाग्यो", "एकदम", "रमाइलो"]


def test_devanagari_digits_optional_normalization():
    raw = "टिकट मूल्य ५०० रुपैयाँ।"
    assert "५००" in clean_text(raw, normalize_digits=False)
    assert "500" in clean_text(raw, normalize_digits=True)


def test_script_detection():
    assert detect_script("आजको खाना एकदमै मिठो छ।") == "devanagari"
    assert detect_script("Aaja ko khana ekdam mitho cha!") == "roman"
    assert detect_script("यो app एकदम smooth चलेको छ।") == "mixed"
    assert detect_script("😀🔥!!!") == "other"
    assert detect_script("   ") == "other"


def test_script_stats_ratios():
    stats = script_stats("यो app राम्रो")
    assert stats["script"] == "mixed"
    assert stats["devanagari_chars"] > 0
    assert stats["latin_chars"] == 3
    assert abs(float(stats["devanagari_ratio"]) + float(stats["latin_ratio"]) - 1.0) < 1e-3


def test_has_meaningful_text_edge_cases():
    assert not has_meaningful_text("")
    assert not has_meaningful_text("   ।॥  ")
    assert not has_meaningful_text("😂😂😂")
    assert has_meaningful_text("राम्रो")
    assert has_meaningful_text("123")
