"""Evaluation, confusion matrix visualization, and inference latency benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_utils import (
    LABELS,
    PROJECT_ROOT,
    RANDOM_STATE,
    get_split_frames,
    load_dataset,
)
from src.models import get_model_builders

RESULTS_DIR = PROJECT_ROOT / "results"


def measure_latency_ms(pipeline, texts: List[str], repeats: int = 3) -> Dict[str, float]:
    """Measure single-sample inference latency (mean and p95 in milliseconds)."""
    # Warm up
    if texts:
        pipeline.predict([texts[0]])
        if hasattr(pipeline, "predict_proba"):
            pipeline.predict_proba([texts[0]])

    durations_ms: List[float] = []
    for _ in range(repeats):
        for text in texts:
            t0 = time.perf_counter()
            if hasattr(pipeline, "predict_proba"):
                pipeline.predict_proba([text])
            else:
                pipeline.predict([text])
            durations_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(durations_ms, dtype=float)
    return {
        "n_calls": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: List[str],
    title: str,
    out_path: Path,
) -> None:
    """Save a clean annotated confusion matrix heatmap as PNG."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=160)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            row_sum = int(cm[i].sum())
            pct = (val / row_sum * 100.0) if row_sum else 0.0
            color = "white" if val > thresh else "#1f2937"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
                fontweight="medium",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_all(results_dir: Path = RESULTS_DIR) -> Dict[str, object]:
    """Run held-out test and 5-fold OOF evaluation for every model."""
    results_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train_df, val_df, test_df = get_split_frames(df)
    builders = get_model_builders(RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    all_metrics: Dict[str, object] = {}
    text_lines: List[str] = [
        "Nepali Sentiment Classifier — Evaluation Report",
        "=" * 52,
        f"Dataset: {len(df)} samples | train={len(train_df)}, val={len(val_df)}, test={len(test_df)}",
        f"Labels: {LABELS}",
        "",
    ]

    best_real_name = ""
    best_real_cv = -1.0
    best_oof_cm = None
    best_test_cm = None

    for name, builder in builders.items():
        model = builder()
        model.fit(train_df["clean_text"], train_df["label"])

        val_pred = model.predict(val_df["clean_text"])
        test_pred = model.predict(test_df["clean_text"])
        oof_pred = cross_val_predict(builder(), df["clean_text"], df["label"], cv=cv)

        val_macro_f1 = float(f1_score(val_df["label"], val_pred, average="macro"))
        test_macro_f1 = float(f1_score(test_df["label"], test_pred, average="macro"))
        test_weighted_f1 = float(f1_score(test_df["label"], test_pred, average="weighted"))
        oof_macro_f1 = float(f1_score(df["label"], oof_pred, average="macro"))
        oof_weighted_f1 = float(f1_score(df["label"], oof_pred, average="weighted"))

        test_report = classification_report(
            test_df["label"],
            test_pred,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        )
        oof_report = classification_report(
            df["label"],
            oof_pred,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        )
        test_cm = confusion_matrix(test_df["label"], test_pred, labels=LABELS)
        oof_cm = confusion_matrix(df["label"], oof_pred, labels=LABELS)

        # Subset breakdown on OOF predictions: Devanagari vs Roman/code-mixed
        dev_mask = df["script"] == "devanagari"
        rm_mask = df["script"].isin(["roman", "mixed"])
        dev_macro_f1 = float(
            f1_score(df.loc[dev_mask, "label"], oof_pred[dev_mask], average="macro")
        )
        rm_macro_f1 = float(
            f1_score(df.loc[rm_mask, "label"], oof_pred[rm_mask], average="macro")
        )

        latency = measure_latency_ms(model, test_df["clean_text"].tolist(), repeats=3)

        all_metrics[name] = {
            "val_macro_f1": round(val_macro_f1, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "test_weighted_f1": round(test_weighted_f1, 4),
            "oof_macro_f1": round(oof_macro_f1, 4),
            "oof_weighted_f1": round(oof_weighted_f1, 4),
            "oof_devanagari_macro_f1": round(dev_macro_f1, 4),
            "oof_roman_mixed_macro_f1": round(rm_macro_f1, 4),
            "per_class_test": {
                lbl: {
                    "precision": round(float(test_report[lbl]["precision"]), 4),
                    "recall": round(float(test_report[lbl]["recall"]), 4),
                    "f1": round(float(test_report[lbl]["f1-score"]), 4),
                    "support": int(test_report[lbl]["support"]),
                }
                for lbl in LABELS
            },
            "per_class_oof": {
                lbl: {
                    "precision": round(float(oof_report[lbl]["precision"]), 4),
                    "recall": round(float(oof_report[lbl]["recall"]), 4),
                    "f1": round(float(oof_report[lbl]["f1-score"]), 4),
                    "support": int(oof_report[lbl]["support"]),
                }
                for lbl in LABELS
            },
            "confusion_matrix_test": test_cm.tolist(),
            "confusion_matrix_oof": oof_cm.tolist(),
            "latency": latency,
        }

        text_lines.extend(
            [
                f"Model: {name}",
                f"  Val macro-F1      : {val_macro_f1:.4f}",
                f"  Test macro-F1     : {test_macro_f1:.4f} (weighted: {test_weighted_f1:.4f})",
                f"  5-fold OOF mF1    : {oof_macro_f1:.4f} (weighted: {oof_weighted_f1:.4f})",
                f"  OOF Devanagari mF1: {dev_macro_f1:.4f} (n={int(dev_mask.sum())})",
                f"  OOF Roman/Mix mF1 : {rm_macro_f1:.4f} (n={int(rm_mask.sum())})",
                f"  Latency (1-sample): mean={latency['mean_ms']:.3f} ms, p95={latency['p95_ms']:.3f} ms",
                "  Test per-class F1 :",
                *[
                    f"    {lbl:8s} P={test_report[lbl]['precision']:.3f} R={test_report[lbl]['recall']:.3f} F1={test_report[lbl]['f1-score']:.3f} (n={int(test_report[lbl]['support'])})"
                    for lbl in LABELS
                ],
                "",
            ]
        )

        if name != "dummy_majority" and oof_macro_f1 > best_real_cv:
            best_real_cv = oof_macro_f1
            best_real_name = name
            best_oof_cm = oof_cm
            best_test_cm = test_cm

    assert best_oof_cm is not None and best_test_cm is not None
    payload = {
        "best_model_by_oof_macro_f1": best_real_name,
        "labels": LABELS,
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "models": all_metrics,
    }

    (results_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "model": best_real_name,
                "labels": LABELS,
                "test": best_test_cm.tolist(),
                "oof_5fold": best_oof_cm.tolist(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (results_dir / "evaluation_report.txt").write_text(
        "\n".join(text_lines), encoding="utf-8"
    )

    save_confusion_matrix_plot(
        best_oof_cm,
        LABELS,
        f"5-Fold OOF Confusion Matrix — {best_real_name} (n={len(df)})",
        results_dir / "confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        best_test_cm,
        LABELS,
        f"Held-Out Test Confusion Matrix — {best_real_name} (n={len(test_df)})",
        results_dir / "confusion_matrix_test.png",
    )
    return payload


if __name__ == "__main__":
    evaluate_all()
    print((RESULTS_DIR / "evaluation_report.txt").read_text(encoding="utf-8"))
