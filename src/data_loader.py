"""Dataset loading, leakage-free deduplication, and EDA summary for CrisisBench-English (~157k tweets)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.preprocessing import clean_tweet

SEED = 42

CRISISBENCH_URLS = {
    "train": "https://huggingface.co/api/datasets/QCRI/CrisisBench-english/parquet/informativeness/train/0.parquet",
    "dev": "https://huggingface.co/api/datasets/QCRI/CrisisBench-english/parquet/informativeness/dev/0.parquet",
    "test": "https://huggingface.co/api/datasets/QCRI/CrisisBench-english/parquet/informativeness/test/0.parquet",
}


def ensure_raw_parquet(raw_dir: Path) -> None:
    """Download CrisisBench-English informativeness parquet splits if not already cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split, url in CRISISBENCH_URLS.items():
        target = raw_dir / f"{split}.parquet"
        if not target.exists():
            print(f"Downloading CrisisBench {split} split from Hugging Face...")
            urllib.request.urlretrieve(url, target)


def _prepare_split(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["event"] = df["event"].fillna("unknown").astype(str)
    out["source"] = df["source"].fillna("unknown").astype(str)
    out["clean_text"] = out["text"].apply(clean_tweet)
    out["target"] = (df["class_label"].astype(str) == "informative").astype(int)
    out["word_count"] = out["text"].str.split().str.len()
    out["char_count"] = out["text"].str.len()
    out = out[out["clean_text"].str.len() > 0].copy()
    return out


def load_and_prepare_splits(
    raw_dir: str | Path = "data/raw/crisisbench",
    processed_dir: str | Path = "data/processed",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load CrisisBench-English (156,899 tweets), remove cross-split text leakage, and save splits."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    ensure_raw_parquet(raw_dir)

    raw_train = pd.read_parquet(raw_dir / "train.parquet")
    raw_dev = pd.read_parquet(raw_dir / "dev.parquet")
    raw_test = pd.read_parquet(raw_dir / "test.parquet")
    raw_total = len(raw_train) + len(raw_dev) + len(raw_test)

    train_df = _prepare_split(raw_train).drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    train_texts = set(train_df["clean_text"])

    val_df = _prepare_split(raw_dev).drop_duplicates(subset=["clean_text"])
    val_df = val_df[~val_df["clean_text"].isin(train_texts)].reset_index(drop=True)
    seen_texts = train_texts | set(val_df["clean_text"])

    test_df = _prepare_split(raw_test).drop_duplicates(subset=["clean_text"])
    test_df = test_df[~test_df["clean_text"].isin(seen_texts)].reset_index(drop=True)

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    top_events = (
        combined[combined["event"] != "disaster_events"]["event"]
        .value_counts()
        .head(10)
        .to_dict()
    )
    top_sources = combined["source"].value_counts().head(10).to_dict()

    eda_summary = {
        "dataset_name": "QCRI/CrisisBench-english (Informativeness)",
        "raw_rows": int(raw_total),
        "deduplicated_rows": int(len(combined)),
        "removed_duplicates_or_leakage": int(raw_total - len(combined)),
        "class_distribution": {
            "not_informative_0": int((combined["target"] == 0).sum()),
            "informative_1": int((combined["target"] == 1).sum()),
        },
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "avg_word_count": round(float(combined["word_count"].mean()), 2),
        "p99_word_count": int(combined["word_count"].quantile(0.99)),
        "avg_char_count": round(float(combined["char_count"].mean()), 2),
        "top_events": {str(k): int(v) for k, v in top_events.items()},
        "top_sources": {str(k): int(v) for k, v in top_sources.items()},
    }

    with open(processed_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return train_df, val_df, test_df, eda_summary


if __name__ == "__main__":
    _, _, _, summary = load_and_prepare_splits()
    print(json.dumps(summary, indent=2))
