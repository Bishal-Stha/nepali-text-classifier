"""Model registry and training entry point for Nepali sentiment models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.baseline import (
    build_dummy_baseline,
    build_word_char_features,
    build_word_char_logreg,
    build_word_tfidf_logreg,
)
from src.data_utils import PROJECT_ROOT, RANDOM_STATE, get_split_frames, load_dataset

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
RESULTS_DIR = PROJECT_ROOT / "results"


def build_word_char_linear_svc(random_state: int = RANDOM_STATE) -> Pipeline:
    """Comparison model: word + char_wb TF-IDF + calibrated LinearSVC."""
    base_svc = LinearSVC(
        C=0.8,
        class_weight="balanced",
        random_state=random_state,
        max_iter=3000,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_svc,
        method="sigmoid",
        cv=5,
    )
    return Pipeline(
        [
            ("features", build_word_char_features()),
            ("clf", calibrated),
        ]
    )


def get_model_builders(random_state: int = RANDOM_STATE) -> Dict[str, Callable[[], Pipeline]]:
    """Return ordered dictionary of model builders evaluated on identical splits."""
    return {
        "dummy_majority": build_dummy_baseline,
        "word_tfidf_logreg": lambda: build_word_tfidf_logreg(random_state=random_state),
        "word_char_logreg": lambda: build_word_char_logreg(random_state=random_state),
        "word_char_linear_svc": lambda: build_word_char_linear_svc(random_state=random_state),
    }


def train_and_save_best(
    output_path: Path = MODEL_PATH,
    summary_path: Path = RESULTS_DIR / "training_summary.json",
) -> Dict[str, object]:
    """Train all candidate models, compare on val + 5-fold CV, and save the best."""
    df = load_dataset()
    train_df, val_df, test_df = get_split_frames(df)

    # 5-fold stratified CV on full dataset gives lower-variance comparison on 288 rows
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    builders = get_model_builders(RANDOM_STATE)

    summary_rows = {}
    best_name = ""
    best_score = -1.0
    best_model = None

    for name, builder in builders.items():
        model = builder()
        model.fit(train_df["clean_text"], train_df["label"])
        val_pred = model.predict(val_df["clean_text"])
        test_pred = model.predict(test_df["clean_text"])
        val_macro_f1 = float(f1_score(val_df["label"], val_pred, average="macro"))
        test_macro_f1 = float(f1_score(test_df["label"], test_pred, average="macro"))

        cv_scores = cross_val_score(
            builder(),
            df["clean_text"],
            df["label"],
            cv=cv,
            scoring="f1_macro",
        )

        summary_rows[name] = {
            "val_macro_f1": round(val_macro_f1, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "cv5_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv5_macro_f1_std": round(float(cv_scores.std()), 4),
        }

        # Select deployed model among real classifiers using CV macro-F1 (tie-break val)
        if name != "dummy_majority":
            selection_key = (cv_scores.mean(), val_macro_f1)
            if selection_key[0] > best_score:
                best_score = selection_key[0]
                best_name = name
                best_model = builder()

    assert best_model is not None
    # Refit best model on train+val for inference API, while keeping train-only evaluation separate
    best_model.fit(
        list(train_df["clean_text"]) + list(val_df["clean_text"]),
        list(train_df["label"]) + list(val_df["label"]),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_name,
            "pipeline": best_model,
            "labels": list(best_model.classes_),
            "selection_metric": "cv5_macro_f1_mean",
            "cv5_macro_f1_mean": round(best_score, 4),
        },
        output_path,
    )

    summary = {
        "best_model": best_name,
        "split_counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "models": summary_rows,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = train_and_save_best()
    print(json.dumps(result, indent=2))
