"""End-to-end training, evaluation, and visualization pipeline on CrisisBench-English."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.data_loader import SEED, load_and_prepare_splits
from src.models import DisasterBiLSTM, get_baseline_models
from src.preprocessing import TweetDataset, Vocabulary

MAX_LEN = 56
BATCH_SIZE = 256
EPOCHS = 12


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Select MPS on Apple Silicon when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute binary classification metrics from true labels and predicted probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def evaluate_bilstm(
    model: DisasterBiLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return average loss, true labels, and probabilities."""
    model.eval()
    total_loss = 0.0
    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []

    with torch.no_grad():
        for input_ids, mask, labels in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            logits, _ = model(input_ids, mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_all.append(probs)
            labels_all.append(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, np.concatenate(labels_all), np.concatenate(probs_all)


def train_bilstm(
    train_df,
    val_df,
    vocab: Vocabulary,
    models_dir: Path,
    device: torch.device,
) -> Tuple[DisasterBiLSTM, dict]:
    """Train DisasterBiLSTM with early stopping on validation F1-score."""
    train_ds = TweetDataset(train_df["clean_text"], train_df["target"], vocab, max_len=MAX_LEN)
    val_ds = TweetDataset(val_df["clean_text"], val_df["target"], vocab, max_len=MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    num_pos = float((train_df["target"] == 1).sum())
    num_neg = float((train_df["target"] == 0).sum())
    pos_weight = torch.tensor([num_neg / max(num_pos, 1.0)], dtype=torch.float32, device=device)

    model = DisasterBiLSTM(
        vocab_size=len(vocab), embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.35
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": [], "val_acc": []}
    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state_path = models_dir / "bilstm_disaster.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        train_probs, train_labels = [], []

        for input_ids, mask, labels in train_loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, _ = model(input_ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            train_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            train_labels.append(labels.cpu().numpy())

        train_loss = running_loss / len(train_ds)
        train_metrics = compute_metrics(np.concatenate(train_labels), np.concatenate(train_probs))

        val_loss, y_val, p_val = evaluate_bilstm(model, val_loader, criterion, device)
        val_metrics = compute_metrics(y_val, p_val)
        scheduler.step(val_metrics["f1"])

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_f1"].append(train_metrics["f1"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_acc"].append(val_metrics["accuracy"])

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} F1: {train_metrics['f1']:.4f} | "
            f"Val Loss: {val_loss:.4f} F1: {val_metrics['f1']:.4f} Acc: {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {"model_state": model.state_dict(), "config": model.config, "max_len": MAX_LEN},
                best_state_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= 3:
                print(f"Early stopping triggered at epoch {epoch}. Best epoch: {best_epoch} (Val F1={best_val_f1:.4f})")
                break

    checkpoint = torch.load(best_state_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    history["best_epoch"] = best_epoch
    return model, history


def save_eda_plot(train_df, eda_summary: dict, outputs_dir: Path) -> None:
    """Create a 3-panel EDA overview figure for CrisisBench-English."""
    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=180)

    # Panel 1: Class Distribution
    counts = eda_summary["class_distribution"]
    labels = ["Not Informative (0)", "Informative Crisis (1)"]
    values = [counts["not_informative_0"], counts["informative_1"]]
    bars = axes[0].bar(labels, values, color=["#4C72B0", "#DD514C"], width=0.55)
    axes[0].set_title("Deduplicated Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Tweets")
    axes[0].set_ylim(0, max(values) * 1.15)
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max(values) * 0.02, f"{val:,}", ha="center", fontweight="bold")

    # Panel 2: Word Count Distribution by Class (clipped <= 50 words for readability)
    for cls, name, color in [(0, "Not Informative", "#4C72B0"), (1, "Informative Crisis", "#DD514C")]:
        subset = train_df.loc[(train_df["target"] == cls) & (train_df["word_count"] <= 50), "word_count"]
        axes[1].hist(subset, bins=25, alpha=0.55, label=name, color=color, density=True)
    axes[1].set_title("Tweet Word Count Density (<= 50 words)", fontweight="bold")
    axes[1].set_xlabel("Words per Tweet")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    # Panel 3: Top Crisis Events
    ev = eda_summary["top_events"]
    ev_names = [k.replace("_", " ").replace("-ontopic", "") for k in list(ev.keys())[:10][::-1]]
    ev_vals = [ev[k] for k in list(ev.keys())[:10][::-1]]
    axes[2].barh(ev_names, ev_vals, color="#C44E52")
    axes[2].set_title("Top 10 Global Disaster Events", fontweight="bold")
    axes[2].set_xlabel("Tweet Count")

    fig.suptitle(
        f"Exploratory Data Analysis — CrisisBench-English ({eda_summary['raw_rows']:,} Raw -> {eda_summary['deduplicated_rows']:,} Clean Tweets)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(outputs_dir / "eda_overview.png", bbox_inches="tight")
    plt.close(fig)


def save_training_curves(history: dict, outputs_dir: Path) -> None:
    """Plot Bi-LSTM training and validation loss and F1 curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#4C72B0")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Validation Loss", color="#DD514C")
    axes[0].axvline(history["best_epoch"], linestyle="--", color="gray", alpha=0.7, label=f"Best Epoch ({history['best_epoch']})")
    axes[0].set_title("Bi-LSTM Binary Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_f1"], marker="o", label="Train F1", color="#4C72B0")
    axes[1].plot(epochs, history["val_f1"], marker="s", label="Validation F1", color="#55A868")
    axes[1].axvline(history["best_epoch"], linestyle="--", color="gray", alpha=0.7, label=f"Best Epoch ({history['best_epoch']})")
    axes[1].set_title("Bi-LSTM F1-Score Trajectory", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(outputs_dir / "bilstm_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def save_evaluation_plots(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    metrics_table: Dict[str, Dict[str, float]],
    outputs_dir: Path,
) -> None:
    """Generate model comparison bar chart, ROC curves, and confusion matrices."""
    model_names = list(metrics_table.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(model_names))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=180)
    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    for i, m in enumerate(metric_keys):
        vals = [metrics_table[name][m] for name in model_names]
        bars = ax.bar(x + (i - 2) * width, vals, width, label=m.upper().replace("_", "-"), color=palette[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="bold")
    ax.set_ylim(0.65, 0.98)
    ax.set_ylabel("Score")
    ax.set_title(f"Held-Out Test Set Performance Comparison (n = {len(y_test):,} tweets)", fontweight="bold")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout()
    plt.savefig(outputs_dir / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=180)
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = metrics_table[name]["roc_auc"]
        lw = 2.6 if "Bi-LSTM" in name else 1.8
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance")
    ax.set_title(f"ROC Curves on Held-Out Test Set (n = {len(y_test):,})", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(outputs_dir / "roc_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
    pair = ["TF-IDF + Logistic Regression", "Bi-LSTM + Attention"]
    for ax, name in zip(axes, pair):
        preds = (model_probs[name] >= 0.5).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues" if "Logistic" in name else "Reds",
            xticklabels=["Not Informative", "Informative Crisis"],
            yticklabels=["Not Informative", "Informative Crisis"],
            ax=ax,
        )
        ax.set_title(f"{name}\n(F1 = {metrics_table[name]['f1']:.4f})", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(outputs_dir / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    models_dir = Path("models")
    outputs_dir = Path("outputs")
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, eda_summary = load_and_prepare_splits()
    print(
        f"Loaded CrisisBench-English: {eda_summary['raw_rows']:,} raw -> {eda_summary['deduplicated_rows']:,} clean "
        f"(Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,})"
    )
    save_eda_plot(train_df, eda_summary, outputs_dir)

    y_test = test_df["target"].to_numpy()
    model_probs: Dict[str, np.ndarray] = {}
    metrics_table: Dict[str, Dict[str, float]] = {}

    baselines = get_baseline_models()
    for name, pipeline in baselines.items():
        print(f"Training {name}...")
        pipeline.fit(train_df["clean_text"], train_df["target"])
        probs = pipeline.predict_proba(test_df["clean_text"])[:, 1]
        model_probs[name] = probs
        metrics_table[name] = compute_metrics(y_test, probs)
        if name == "TF-IDF + Logistic Regression":
            joblib.dump(pipeline, models_dir / "tfidf_logreg.joblib")

    vocab = Vocabulary(min_freq=3, max_size=25000).build(train_df["clean_text"])
    vocab.save(models_dir / "vocab.json")
    print(f"Vocabulary size (built on train split only): {len(vocab):,} tokens")

    bilstm_model, history = train_bilstm(train_df, val_df, vocab, models_dir, device)
    save_training_curves(history, outputs_dir)

    test_ds = TweetDataset(test_df["clean_text"], test_df["target"], vocab, max_len=MAX_LEN)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()
    _, _, bilstm_probs = evaluate_bilstm(bilstm_model, test_loader, criterion, device)

    model_probs["Bi-LSTM + Attention"] = bilstm_probs
    metrics_table["Bi-LSTM + Attention"] = compute_metrics(y_test, bilstm_probs)

    save_evaluation_plots(y_test, model_probs, metrics_table, outputs_dir)

    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_table, f, indent=2)
    with open(models_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("\n=== Held-Out Test Set Results ===")
    for name, m in metrics_table.items():
        print(
            f"{name:30s} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    main()
