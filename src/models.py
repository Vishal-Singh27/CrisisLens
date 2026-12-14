"""Classical NLP baselines and PyTorch Bi-LSTM with Additive Attention."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def get_baseline_models() -> Dict[str, Pipeline]:
    """Return classical TF-IDF NLP baseline pipelines scaled for large crisis corpora."""
    tfidf_params = dict(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=3,
        sublinear_tf=True,
    )
    return {
        "TF-IDF + Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "TF-IDF + Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.5, max_iter=1000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "TF-IDF + Linear SVM": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=42),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


class AdditiveAttention(nn.Module):
    """Computes masked attention weights over Bi-LSTM hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.scorer = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return context vector `(B, H)` and normalized token weights `(B, T)`."""
        energy = torch.tanh(self.proj(hidden_states))
        scores = self.scorer(energy).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), hidden_states).squeeze(1)
        return context, attn_weights


class DisasterBiLSTM(nn.Module):
    """Bidirectional LSTM with Additive Attention for large-scale crisis tweet classification."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropout * 0.8)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = AdditiveAttention(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning logits `(B,)` and token attention weights `(B, T)`."""
        emb = self.embed_drop(self.embedding(input_ids))
        lstm_out, _ = self.lstm(emb)
        context, attn_weights = self.attention(lstm_out, mask)
        logits = self.head(context).squeeze(-1)
        return logits, attn_weights
