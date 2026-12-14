"""NLP text normalization, tokenization, vocabulary management, and PyTorch Dataset utilities."""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
TOKEN_PATTERN = re.compile(r"<url>|<user>|[a-z0-9]+(?:'[a-z]+)?")


def clean_tweet(text: str) -> str:
    """Normalize raw tweet text while preserving disaster-relevant signals.

    Converts URLs to `<url>`, user mentions to `<user>`, strips `#` from hashtags while
    keeping the hashtag word, unescapes HTML entities, and collapses whitespace.
    """
    text = html.unescape(str(text))
    text = URL_PATTERN.sub(" <url> ", text)
    text = MENTION_PATTERN.sub(" <user> ", text)
    text = HASHTAG_PATTERN.sub(r" \1 ", text)
    text = text.lower()
    tokens = TOKEN_PATTERN.findall(text)
    return " ".join(tokens)


def tokenize(cleaned_text: str) -> List[str]:
    """Tokenize pre-cleaned tweet text into word tokens."""
    if not cleaned_text:
        return []
    return cleaned_text.split()


class Vocabulary:
    """Word-to-index vocabulary built exclusively from training text."""

    def __init__(self, min_freq: int = 2, max_size: int = 12000) -> None:
        self.min_freq = min_freq
        self.max_size = max_size
        self.token_to_idx: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx_to_token: list[str] = [PAD_TOKEN, UNK_TOKEN]

    def build(self, texts: Iterable[str]) -> "Vocabulary":
        """Populate vocabulary from an iterable of cleaned text strings."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        most_common = [
            tok for tok, freq in counter.most_common(self.max_size) if freq >= self.min_freq
        ]
        for tok in most_common:
            if tok not in self.token_to_idx:
                self.token_to_idx[tok] = len(self.idx_to_token)
                self.idx_to_token.append(tok)
        return self

    def encode(self, cleaned_text: str, max_len: int = 48) -> Tuple[List[int], List[str]]:
        """Convert cleaned text to fixed-length token IDs and aligned token list."""
        tokens = tokenize(cleaned_text)[:max_len]
        if not tokens:
            tokens = [UNK_TOKEN]
        unk_idx = self.token_to_idx[UNK_TOKEN]
        ids = [self.token_to_idx.get(tok, unk_idx) for tok in tokens]
        if len(ids) < max_len:
            ids.extend([self.token_to_idx[PAD_TOKEN]] * (max_len - len(ids)))
        return ids, tokens

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def save(self, path: str | Path) -> None:
        """Persist vocabulary configuration and token list to JSON."""
        payload = {
            "min_freq": self.min_freq,
            "max_size": self.max_size,
            "idx_to_token": self.idx_to_token,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """Load vocabulary from a saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vocab = cls(min_freq=payload["min_freq"], max_size=payload["max_size"])
        vocab.idx_to_token = payload["idx_to_token"]
        vocab.token_to_idx = {tok: idx for idx, tok in enumerate(vocab.idx_to_token)}
        return vocab


class TweetDataset(Dataset):
    """PyTorch Dataset returning padded token IDs, attention mask, and binary label."""

    def __init__(
        self,
        texts: Iterable[str],
        labels: Iterable[int],
        vocab: Vocabulary,
        max_len: int = 48,
    ) -> None:
        self.encoded_ids: List[List[int]] = []
        self.masks: List[List[int]] = []
        self.labels = [float(y) for y in labels]

        for text in texts:
            ids, _ = vocab.encode(text, max_len=max_len)
            mask = [1 if idx != 0 else 0 for idx in ids]
            self.encoded_ids.append(ids)
            self.masks.append(mask)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.encoded_ids[index], dtype=torch.long),
            torch.tensor(self.masks[index], dtype=torch.bool),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )
