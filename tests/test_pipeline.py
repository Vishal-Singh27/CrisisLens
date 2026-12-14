"""Unit tests for CrisisLens NLP preprocessing, Bi-LSTM forward pass, and inference."""

from pathlib import Path

import torch

from src.models import DisasterBiLSTM
from src.predict import CrisisPredictor
from src.preprocessing import Vocabulary, clean_tweet


def test_clean_tweet_normalizes_urls_mentions_and_hashtags() -> None:
    raw = "BREAKING @AlertNYC: Flash #flooding near Main St! https://t.co/xyz &amp; #evacuate"
    cleaned = clean_tweet(raw)
    assert "<user>" in cleaned
    assert "<url>" in cleaned
    assert "flooding" in cleaned
    assert "evacuate" in cleaned
    assert "&amp;" not in cleaned


def test_vocabulary_build_and_encode_lengths() -> None:
    texts = ["flash flood warning", "flash fire evacuation", "sunny morning coffee"]
    vocab = Vocabulary(min_freq=1, max_size=100).build(texts)
    ids, tokens = vocab.encode("flash flood warning", max_len=10)
    assert len(ids) == 10
    assert tokens == ["flash", "flood", "warning"]
    assert ids[3:] == [0] * 7


def test_bilstm_forward_shape_and_attention_sum() -> None:
    model = DisasterBiLSTM(vocab_size=50, embed_dim=16, hidden_dim=16, num_layers=1)
    input_ids = torch.tensor([[2, 3, 4, 0, 0], [5, 6, 0, 0, 0]], dtype=torch.long)
    mask = input_ids != 0
    logits, attn = model(input_ids, mask)
    assert logits.shape == (2,)
    assert attn.shape == (2, 5)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2), atol=1e-4)
    assert torch.allclose(attn[0, 3:], torch.zeros(2), atol=1e-6)


def test_end_to_end_predictor_if_artifacts_exist() -> None:
    if not Path("models/bilstm_disaster.pt").exists():
        return
    predictor = CrisisPredictor("models")
    res = predictor.predict("Wildfire evacuation ordered near highway!")
    assert 0.0 <= res["bilstm_prob"] <= 1.0
    assert res["bilstm_label"] in {"Informative Crisis", "Not Informative"}
    assert len(res["token_attention"]) > 0
