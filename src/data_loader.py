"""Dataset loading, deduplication, EDA summary generation, and stratified splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_tweet

SEED = 42


def load_and_prepare_splits(
    raw_path: str | Path = "data/raw/disaster_tweets.csv",
    processed_dir: str | Path = "data/processed",
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load raw disaster tweets, deduplicate cleanly, and create stratified train/val/test splits.

    Deduplicates based on normalized tweet text (resolving rare conflicting labels via majority
    vote, dropping exact 50/50 ties) so there is zero leakage across splits.
    """
    raw_path = Path(raw_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    raw_count = len(df)
    null_counts = df.isnull().sum().to_dict()

    df["keyword"] = df["keyword"].fillna("").astype(str).str.replace("%20", " ", regex=False)
    df["location"] = df["location"].fillna("").astype(str)
    df["clean_text"] = df["text"].astype(str).apply(clean_tweet)
    df["word_count"] = df["text"].astype(str).str.split().str.len()
    df["char_count"] = df["text"].astype(str).str.len()

    # Resolve duplicate texts by taking target mean; drop exact 0.5 ambiguous ties
    grouped = (
        df.groupby("clean_text", as_index=False)
        .agg(
            text=("text", "first"),
            keyword=("keyword", "first"),
            target_mean=("target", "mean"),
            word_count=("word_count", "first"),
            char_count=("char_count", "first"),
        )
    )
    grouped = grouped[grouped["clean_text"].str.len() > 0].copy()
    grouped = grouped[grouped["target_mean"] != 0.5].copy()
    grouped["target"] = (grouped["target_mean"] > 0.5).astype(int)
    grouped = grouped.drop(columns=["target_mean"]).reset_index(drop=True)

    # Stratified 70% train / 15% val / 15% test split
    train_df, temp_df = train_test_split(
        grouped, test_size=0.30, stratify=grouped["target"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["target"], random_state=seed
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    top_disaster_keywords = (
        df[df["target"] == 1]["keyword"]
        .replace("", pd.NA)
        .dropna()
        .value_counts()
        .head(12)
        .to_dict()
    )

    eda_summary = {
        "raw_rows": int(raw_count),
        "deduplicated_rows": int(len(grouped)),
        "removed_duplicates_or_ties": int(raw_count - len(grouped)),
        "null_counts_raw": {k: int(v) for k, v in null_counts.items()},
        "class_distribution": {
            "non_disaster_0": int((grouped["target"] == 0).sum()),
            "disaster_1": int((grouped["target"] == 1).sum()),
        },
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "avg_word_count": round(float(grouped["word_count"].mean()), 2),
        "max_word_count": int(grouped["word_count"].max()),
        "avg_char_count": round(float(grouped["char_count"].mean()), 2),
        "top_disaster_keywords": {str(k): int(v) for k, v in top_disaster_keywords.items()},
    }

    with open(processed_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return train_df, val_df, test_df, eda_summary


if __name__ == "__main__":
    _, _, _, summary = load_and_prepare_splits()
    print(json.dumps(summary, indent=2))
