"""Inference helper and Input/Output snapshot generator for CrisisLens."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import torch

from src.models import DisasterBiLSTM
from src.preprocessing import Vocabulary, clean_tweet


def classify_severity(prob: float) -> str:
    """Map disaster probability to an emergency triage severity tier."""
    if prob >= 0.85:
        return "CRITICAL ALERT"
    if prob >= 0.65:
        return "HIGH RISK"
    if prob >= 0.50:
        return "MODERATE WATCH"
    return "NON-CRISIS"


class CrisisPredictor:
    """Loads trained Bi-LSTM + Attention and TF-IDF Logistic Regression models for inference."""

    def __init__(self, models_dir: str | Path = "models") -> None:
        models_dir = Path(models_dir)
        self.device = torch.device("cpu")
        self.vocab = Vocabulary.load(models_dir / "vocab.json")
        self.baseline = joblib.load(models_dir / "tfidf_logreg.joblib")

        ckpt = torch.load(models_dir / "bilstm_disaster.pt", map_location=self.device, weights_only=True)
        self.max_len = ckpt["max_len"]
        self.bilstm = DisasterBiLSTM(**ckpt["config"]).to(self.device)
        self.bilstm.load_state_dict(ckpt["model_state"])
        self.bilstm.eval()

    def predict(self, raw_text: str) -> Dict:
        """Predict disaster probability, token attention weights, and baseline comparison."""
        cleaned = clean_tweet(raw_text)
        ids, tokens = self.vocab.encode(cleaned, max_len=self.max_len)
        mask = [1 if idx != 0 else 0 for idx in ids]

        input_tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_tensor = torch.tensor([mask], dtype=torch.bool, device=self.device)

        with torch.no_grad():
            logits, attn_weights = self.bilstm(input_tensor, mask_tensor)
            bilstm_prob = float(torch.sigmoid(logits).item())

        weights = attn_weights.squeeze(0).tolist()[: len(tokens)]
        token_attention: List[Tuple[str, float]] = list(zip(tokens, weights))
        top_tokens = sorted(token_attention, key=lambda x: x[1], reverse=True)[:4]

        baseline_prob = float(self.baseline.predict_proba([cleaned])[0, 1])

        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "bilstm_prob": round(bilstm_prob, 4),
            "bilstm_label": "Informative Crisis" if bilstm_prob >= 0.5 else "Not Informative",
            "severity": classify_severity(bilstm_prob),
            "baseline_prob": round(baseline_prob, 4),
            "baseline_label": "Informative Crisis" if baseline_prob >= 0.5 else "Not Informative",
            "token_attention": [(tok, round(w, 4)) for tok, w in token_attention],
            "top_trigger_tokens": [(tok, round(w, 4)) for tok, w in top_tokens],
        }


SAMPLE_CASES = [
    "Flash flood warning issued near Riverside Bridge; water rising rapidly and residents urged to evacuate immediately!",
    "13,000 residents receive wildfire evacuation orders in Northern California as smoke engulfs highway.",
    "Magnitude 6.2 earthquake hits coastal town, multiple buildings damaged and emergency crews deployed.",
    "My inbox is completely flooded with unread emails after taking two days off lol",
    "Just dropped my new playlist and every single track is straight fire!! #music",
    "Watching a disaster movie tonight with way too much popcorn on the couch.",
]


def generate_io_snapshots(
    models_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
) -> List[Dict]:
    """Generate visual Input & Output snapshots using live predictions from the trained model."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    predictor = CrisisPredictor(models_dir)
    results = [predictor.predict(text) for text in SAMPLE_CASES]

    with open(outputs_dir / "io_snapshots.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    fig, ax = plt.subplots(figsize=(14, 9.2), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        96.8,
        "CrisisLens — Live Model Input & Output Snapshots (156k CrisisBench Corpus)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1B263B",
    )
    ax.text(
        50,
        93.6,
        "Bi-LSTM + Additive Attention emergency triage vs. metaphorical/noise filtering (SDG 13 & SDG 11)",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#415A77",
    )

    row_height = 13.4
    top_y = 89.5

    for idx, item in enumerate(results):
        y = top_y - idx * (row_height + 1.4)
        is_disaster = item["bilstm_label"] == "Informative Crisis"
        accent = "#C1121F" if is_disaster else "#2A9D8F"
        bg = "#FFF5F5" if is_disaster else "#F2FBF9"

        card = patches.FancyBboxPatch(
            (2, y - row_height),
            96,
            row_height,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            linewidth=1.3,
            edgecolor=accent,
            facecolor=bg,
        )
        ax.add_patch(card)

        wrapped_input = textwrap.fill(f"INPUT {idx + 1}: \"{item['raw_text']}\"", width=72)
        ax.text(4, y - 2.3, wrapped_input, fontsize=9.2, fontweight="bold", color="#1D3557", va="top")

        triggers = ", ".join(f"{tok} ({w:.2f})" for tok, w in item["top_trigger_tokens"])
        ax.text(4, y - 9.8, f"Top Attention Tokens: {triggers}", fontsize=8.3, color="#495057", va="top")

        badge_text = f"{item['bilstm_label'].upper()}\nProb: {item['bilstm_prob']:.1%} | {item['severity']}"
        badge = patches.FancyBboxPatch(
            (72, y - row_height + 2.2),
            24,
            row_height - 4.4,
            boxstyle="round,pad=0.4,rounding_size=1.0",
            linewidth=0,
            facecolor=accent,
        )
        ax.add_patch(badge)
        ax.text(84, y - row_height / 2 + 0.6, badge_text, ha="center", va="center", fontsize=8.7, fontweight="bold", color="white")
        ax.text(
            84,
            y - row_height + 1.2,
            f"TF-IDF Baseline: {item['baseline_prob']:.1%}",
            ha="center",
            va="center",
            fontsize=7.3,
            color="#343A40",
        )

    plt.tight_layout()
    plt.savefig(outputs_dir / "io_snapshots.png", bbox_inches="tight")
    plt.close(fig)
    return results


if __name__ == "__main__":
    snapshots = generate_io_snapshots()
    for s in snapshots:
        print(f"[{s['bilstm_label']} {s['bilstm_prob']:.2%}] {s['raw_text'][:70]}...")
