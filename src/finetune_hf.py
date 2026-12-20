"""Optional Hugging Face transformer fine-tuning script (GPU-ready).

NOT run as part of the default local pipeline because the host `/` partition
has limited free disk space (~3.3 GB) for large multilingual model caches.
Published metrics in README.md come from the two local classical models.

When running on a machine with sufficient disk space and a CUDA GPU
(defaults tuned for an RTX 2050 4 GB VRAM):

    python -m src.finetune_hf \\
        --model_name xlm-roberta-base \\
        --output_dir artifacts/hf_nepali_sentiment \\
        --epochs 5 \\
        --batch_size 8 \\
        --grad_accum 2 \\
        --fp16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_utils import LABELS, get_split_frames, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a multilingual transformer on Nepali sentiment data."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlm-roberta-base",
        help="HF hub model id (e.g., xlm-roberta-base or Shushant/nepaliBERT).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="artifacts/hf_nepali_sentiment",
        help="Directory to save fine-tuned checkpoints and metrics.",
    )
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision (CUDA).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        import numpy as np
        import torch
        from sklearn.metrics import f1_score
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise SystemExit(
            "Optional GPU dependencies missing. Install torch and transformers "
            "before running src/finetune_hf.py."
        ) from exc

    set_seed(args.seed)
    label2id = {label: i for i, label in enumerate(LABELS)}
    id2label = {i: label for label, i in label2id.items()}

    df = load_dataset()
    train_df, val_df, test_df = get_split_frames(df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    class SentimentDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=args.max_length,
            )
            self.labels = [label2id[label] for label in labels]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_ds = SentimentDataset(train_df["clean_text"], train_df["label"])
    val_ds = SentimentDataset(val_df["clean_text"], val_df["label"])
    test_ds = SentimentDataset(test_df["clean_text"], test_df["label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "weighted_f1": float(f1_score(labels, preds, average="weighted")),
        }

    use_fp16 = bool(args.fp16 and torch.cuda.is_available())
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=use_fp16,
        seed=args.seed,
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    val_metrics = trainer.evaluate(val_ds)
    test_metrics = trainer.evaluate(test_ds)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_name": args.model_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (out_dir / "hf_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
