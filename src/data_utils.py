"""Dataset loading and deterministic stratified split utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.clean import clean_text, detect_script

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "nepali_sentiment.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "split_indices.json"
LABELS: List[str] = ["negative", "neutral", "positive"]
RANDOM_STATE = 42


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Nepali sentiment CSV and attach cleaned text and script."""
    df = pd.read_csv(path, encoding="utf-8")
    df["clean_text"] = df["text"].astype(str).map(clean_text)
    df["script"] = df["text"].astype(str).map(detect_script)
    return df


def create_or_load_splits(
    df: pd.DataFrame | None = None,
    split_path: Path = SPLIT_PATH,
    seed: int = RANDOM_STATE,
    force: bool = False,
) -> Dict[str, List[int]]:
    """Create (or load) a fixed-seed stratified 70 / 15 / 15 index split."""
    if split_path.exists() and not force:
        data = json.loads(split_path.read_text(encoding="utf-8"))
        return {
            "train": list(data["train"]),
            "val": list(data["val"]),
            "test": list(data["test"]),
        }

    if df is None:
        df = load_dataset()

    indices = list(range(len(df)))
    labels = df["label"].tolist()

    # 70% train, 30% temp (split evenly into 15% val / 15% test)
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    splits = {
        "seed": seed,
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return {"train": splits["train"], "val": splits["val"], "test": splits["test"]}


def get_split_frames(
    df: pd.DataFrame | None = None,
    split_path: Path = SPLIT_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train_df, val_df, test_df) using fixed split indices."""
    if df is None:
        df = load_dataset()
    splits = create_or_load_splits(df, split_path=split_path)
    return (
        df.iloc[splits["train"]].reset_index(drop=True),
        df.iloc[splits["val"]].reset_index(drop=True),
        df.iloc[splits["test"]].reset_index(drop=True),
    )


if __name__ == "__main__":
    frame = load_dataset()
    sp = create_or_load_splits(frame, force=True)
    for name in ("train", "val", "test"):
        sub = frame.iloc[sp[name]]
        print(f"{name}: n={len(sub)}, labels={sub['label'].value_counts().sort_index().to_dict()}")
