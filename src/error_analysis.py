"""Error analysis on out-of-fold cross-validation predictions (plus test count).

Because the held-out test split has only 44 rows (fewer than 30 errors), we
analyze 5-fold stratified out-of-fold (OOF) errors over all 288 examples and
explicitly label them as "OOF cross-validation errors" separately from the
"held-out test errors" count.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_utils import (
    LABELS,
    PROJECT_ROOT,
    RANDOM_STATE,
    get_split_frames,
    load_dataset,
)
from src.models import build_word_char_logreg

RESULTS_DIR = PROJECT_ROOT / "results"

NEGATION_MARKERS = {
    "छैन",
    "छैनन्",
    "थिएन",
    "थिएनन्",
    "भएन",
    "परेन",
    "सकेन",
    "सक्दिनँ",
    "हुँदैन",
    "हुँदैनन्",
    "रहेन",
    "रहेनछ",
    "लागेन",
    "आएन",
    "नभएको",
    "नरहेको",
    "chaina",
    "thiyena",
    "garena",
    "aayena",
    "haina",
}

CONTRAST_MARKERS = {"तर", "तैपनि", "चाहिँ", "tara", "कहिलेकाहीँ"}


def categorize_error(row: Dict[str, object], oof_vocab: set[str] | None = None) -> List[str]:
    """Return ordered list of error categories (first is primary)."""
    tags: List[str] = []
    text_clean = str(row["clean_text"])
    tokens = set(text_clean.split())
    word_count = len(text_clean.split())
    challenge_tag = str(row.get("challenge_tag", ""))
    script = str(row.get("script", ""))

    if script in {"roman", "mixed"} or challenge_tag == "code_mixed_roman":
        tags.append("code_mixed_roman")
    if challenge_tag == "negation" or (tokens & NEGATION_MARKERS):
        tags.append("negation")
    if challenge_tag == "sarcasm_mixed" or (tokens & CONTRAST_MARKERS) or "भए पनि" in text_clean:
        tags.append("sarcasm_ambiguous")
    if word_count <= 3 or challenge_tag == "short_text":
        tags.append("short_text")
    if challenge_tag == "spelling_variant":
        tags.append("spelling_variant")

    if oof_vocab is not None:
        oov_tokens = [t for t in tokens if t not in oof_vocab]
        if len(oov_tokens) / max(len(tokens), 1) >= 0.6:
            tags.append("vocab_oov")

    if not tags:
        tags.append("vocab_oov")
    return tags


def run_error_analysis(results_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    """Generate error_analysis.json, error_analysis.txt, and sample_predictions.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train_df, _, test_df = get_split_frames(df)

    # Best local model by CV macro-F1 (word + char_wb TF-IDF + LogisticRegression)
    model_name = "word_char_logreg"
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = cross_val_predict(
        build_word_char_logreg(RANDOM_STATE),
        df["clean_text"],
        df["label"],
        cv=cv,
    )
    oof_proba = cross_val_predict(
        build_word_char_logreg(RANDOM_STATE),
        df["clean_text"],
        df["label"],
        cv=cv,
        method="predict_proba",
    )

    # Held-out test error count for transparency
    test_model = build_word_char_logreg(RANDOM_STATE)
    test_model.fit(train_df["clean_text"], train_df["label"])
    test_pred = test_model.predict(test_df["clean_text"])
    test_error_count = int((test_pred != test_df["label"].values).sum())

    # Full-corpus token frequencies (to flag rare/unseen tokens approximate to OOV)
    token_freq = Counter(t for txt in df["clean_text"] for t in txt.split())
    common_vocab = {t for t, c in token_freq.items() if c >= 2}

    errors: List[Dict[str, object]] = []
    primary_counts: Counter[str] = Counter()
    all_tag_counts: Counter[str] = Counter()
    confusion_pairs: Counter[str] = Counter()

    classes = list(test_model.classes_)
    for idx, row in df.iterrows():
        pred = str(oof_pred[idx])
        true = str(row["label"])
        if pred == true:
            continue
        probs = {
            classes[j]: round(float(oof_proba[idx, j]), 4)
            for j in range(len(classes))
        }
        cats = categorize_error(row.to_dict(), oof_vocab=common_vocab)
        primary_counts[cats[0]] += 1
        for c in cats:
            all_tag_counts[c] += 1
        confusion_pairs[f"{true} -> {pred}"] += 1

        errors.append(
            {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "true_label": true,
                "pred_label": pred,
                "probabilities": probs,
                "script": str(row["script"]),
                "challenge_tag": str(row["challenge_tag"]),
                "primary_category": cats[0],
                "all_categories": cats,
            }
        )

    # Build 5 concrete representative sample predictions from OOF (including real failure)
    chosen_ids: List[str] = []
    # 1. Clear Devanagari positive
    for _, row in df[(df["label"] == "positive") & (df["script"] == "devanagari") & (df["challenge_tag"] == "standard")].iterrows():
        if oof_pred[row.name] == "positive":
            chosen_ids.append(str(row["id"]))
            break
    # 2. Clear Devanagari negative
    for _, row in df[(df["label"] == "negative") & (df["script"] == "devanagari") & (df["challenge_tag"] == "standard")].iterrows():
        if oof_pred[row.name] == "negative":
            chosen_ids.append(str(row["id"]))
            break
    # 3. Clear Devanagari neutral
    for _, row in df[(df["label"] == "neutral") & (df["script"] == "devanagari") & (df["challenge_tag"] == "standard")].iterrows():
        if oof_pred[row.name] == "neutral":
            chosen_ids.append(str(row["id"]))
            break
    # 4. Roman/code-mixed prediction (correct or wrong)
    for _, row in df[df["script"] == "roman"].iterrows():
        if oof_pred[row.name] == row["label"]:
            chosen_ids.append(str(row["id"]))
            break
    # 5. Real sarcasm/negation failure
    failure_pick = next(
        (e["id"] for e in errors if e["primary_category"] in {"sarcasm_ambiguous", "negation"}),
        errors[0]["id"] if errors else None,
    )
    if failure_pick:
        chosen_ids.append(str(failure_pick))

    sample_predictions = []
    for sid in chosen_ids[:5]:
        row = df[df["id"] == sid].iloc[0]
        ridx = int(row.name)
        probs = {classes[j]: round(float(oof_proba[ridx, j]), 4) for j in range(len(classes))}
        sample_predictions.append(
            {
                "id": sid,
                "text": str(row["text"]),
                "true_label": str(row["label"]),
                "pred_label": str(oof_pred[ridx]),
                "confidence": max(probs.values()),
                "probabilities": probs,
                "script": str(row["script"]),
                "challenge_tag": str(row["challenge_tag"]),
                "correct": bool(oof_pred[ridx] == row["label"]),
            }
        )

    payload = {
        "model": model_name,
        "error_source": "5-fold stratified OOF cross-validation errors",
        "oof_total_samples": len(df),
        "oof_error_count": len(errors),
        "oof_error_rate": round(len(errors) / len(df), 4),
        "held_out_test_samples": len(test_df),
        "held_out_test_error_count": test_error_count,
        "note": (
            f"Held-out test split alone has {test_error_count} errors out of "
            f"{len(test_df)} samples (<30), so full qualitative categorization "
            f"uses all {len(errors)} OOF cross-validation errors."
        ),
        "primary_category_counts": dict(primary_counts.most_common()),
        "multi_label_category_counts": dict(all_tag_counts.most_common()),
        "top_confusion_pairs": dict(confusion_pairs.most_common()),
        "errors": errors,
    }

    (results_dir / "error_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "sample_predictions.json").write_text(
        json.dumps(sample_predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"Error Analysis — {model_name}",
        "=" * 52,
        f"Source: {payload['error_source']}",
        f"OOF errors: {len(errors)} / {len(df)} ({payload['oof_error_rate']*100:.1f}%)",
        f"Held-out test errors: {test_error_count} / {len(test_df)}",
        "",
        "Primary category counts:",
        *[f"  {k:20s}: {v}" for k, v in primary_counts.most_common()],
        "",
        "Confusion pairs (true -> predicted):",
        *[f"  {k:24s}: {v}" for k, v in confusion_pairs.most_common()],
        "",
        "All OOF misclassified examples:",
    ]
    for e in errors:
        lines.append(
            f"  [{e['id']}] ({e['primary_category']} | {e['script']}) "
            f"true={e['true_label']} pred={e['pred_label']} :: {e['text']}"
        )
    (results_dir / "error_analysis.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    out = run_error_analysis()
    print((RESULTS_DIR / "error_analysis.txt").read_text(encoding="utf-8")[:2500])
