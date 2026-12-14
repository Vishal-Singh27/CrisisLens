"""Interactive Streamlit dashboard for CrisisLens (SDG 13 & SDG 11 Disaster NLP)."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import SAMPLE_CASES, CrisisPredictor

st.set_page_config(
    page_title="CrisisLens | SDG 13 & 11 Disaster NLP",
    page_icon="🚨",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> CrisisPredictor:
    return CrisisPredictor("models")


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_attention_html(token_attention: list[tuple[str, float]]) -> str:
    """Render tokens with background alpha proportional to Bi-LSTM attention weight."""
    if not token_attention:
        return ""
    max_w = max((w for _, w in token_attention), default=1.0) or 1.0
    pills = []
    for tok, w in token_attention:
        norm = min(1.0, w / max_w)
        alpha = 0.08 + 0.62 * norm
        text_color = "#FFFFFF" if norm > 0.65 else "#1B263B"
        safe_tok = html.escape(tok)
        pills.append(
            f"<span title='Attention: {w:.4f}' "
            f"style='display:inline-block;margin:3px 4px;padding:4px 9px;border-radius:6px;"
            f"background:rgba(193,18,31,{alpha:.2f});color:{text_color};"
            f"font-family:monospace;font-size:0.95rem;border:1px solid rgba(193,18,31,0.25);'>"
            f"{safe_tok} <small style='opacity:0.75'>({w:.2f})</small></span>"
        )
    return "".join(pills)


def render_local_image(path: str | Path, caption: str) -> None:
    """Embed a local PNG inline via base64 to avoid Streamlit Starlette media route issues."""
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    safe_cap = html.escape(caption)
    st.markdown(
        f"<figure style='margin:0 0 1.5rem 0;'>"
        f"<img src='data:image/png;base64,{b64}' alt='{safe_cap}' "
        f"style='width:100%;height:auto;border-radius:8px;border:1px solid rgba(128,128,128,0.2);' />"
        f"<figcaption style='text-align:center;font-size:0.88rem;opacity:0.75;margin-top:6px;'>{safe_cap}</figcaption>"
        f"</figure>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.title("🚨 CrisisLens: Disaster & Climate Crisis Classifier")
    st.markdown(
        "**Applied ML & NLP (Bi-LSTM + Additive Attention)** trained on **156k+ CrisisBench tweets** "
        "for **UN SDG 13 (Climate Action)** & **UN SDG 11 (Sustainable Cities & Communities)**."
    )

    models_ready = Path("models/bilstm_disaster.pt").exists() and Path("models/metrics.json").exists()
    if not models_ready:
        st.error("Trained models not found. Run `python3 -m src.train` first.")
        st.stop()

    predictor = load_predictor()
    metrics = load_json("models/metrics.json")
    eda = load_json("data/processed/eda_summary.json")

    with st.sidebar:
        st.header("Model Overview")
        bilstm_m = metrics.get("Bi-LSTM + Attention", {})
        logreg_m = metrics.get("TF-IDF + Logistic Regression", {})
        st.metric("Bi-LSTM Test F1", f"{bilstm_m.get('f1', 0):.4f}")
        st.metric("Bi-LSTM ROC-AUC", f"{bilstm_m.get('roc_auc', 0):.4f}")
        st.metric("TF-IDF LogReg F1", f"{logreg_m.get('f1', 0):.4f}")
        st.caption(f"Test set: {eda['splits']['test']:,} unseen tweets")
        st.divider()
        st.subheader("Quick Example Tweets")
        if "tweet_input" not in st.session_state:
            st.session_state["tweet_input"] = SAMPLE_CASES[0]
        for i, sample in enumerate(SAMPLE_CASES):
            label = "Crisis" if i < 3 else "Metaphor/Noise"
            if st.button(f"{label} #{i + 1}", key=f"sample_{i}", width="stretch"):
                st.session_state["tweet_input"] = sample
        st.divider()
        st.subheader("Collaborators")
        st.markdown(
            "- **Vishal Singh** (`25225028`)\n"
            "- **Shradha Verma** (`25225021`)\n"
            "- **Yasmin Devaragattu** (`25225010`)"
        )

    tab1, tab2, tab3 = st.tabs(
        ["🔍 Live Triage & Attention", "📂 Batch Emergency Triage", "📊 Evaluation & EDA"]
    )

    with tab1:
        user_text = st.text_area(
            "Enter a social media post, emergency alert, or news headline:",
            key="tweet_input",
            height=110,
        )
        if st.button("Analyze Post", type="primary"):
            if not user_text.strip():
                st.warning("Please enter some text to analyze.")
            else:
                res = predictor.predict(user_text)
                col1, col2, col3 = st.columns(3)
                is_crisis = res["bilstm_label"] == "Informative Crisis"

                with col1:
                    short_label = "Crisis" if is_crisis else "Non-Crisis"
                    st.metric(
                        "Bi-LSTM + Attention",
                        short_label,
                        delta=res["severity"],
                        delta_color="inverse" if is_crisis else "normal",
                    )
                with col2:
                    st.metric("Crisis Probability", f"{res['bilstm_prob']:.1%}")
                    st.progress(min(max(res["bilstm_prob"], 0.0), 1.0))
                with col3:
                    base_short = "Crisis" if res["baseline_label"] == "Informative Crisis" else "Non-Crisis"
                    st.metric(
                        "TF-IDF Baseline (LogReg)",
                        base_short,
                        delta=f"{res['baseline_prob']:.1%} prob",
                        delta_color="off",
                    )

                st.subheader("Word-Level Attention Explainability")
                st.caption("Darker red highlights indicate words the Bi-LSTM attention mechanism weighted most heavily:")
                st.markdown(render_attention_html(res["token_attention"]), unsafe_allow_html=True)

                with st.expander("View Preprocessed Tokens & Raw JSON Output"):
                    st.write("**Cleaned Text:**", f"`{res['cleaned_text']}`")
                    st.json(res)

    with tab2:
        st.subheader("Batch Triage for Incoming Crisis Feeds")
        uploaded = st.file_uploader("Upload a CSV containing a `text` column", type=["csv"])
        use_sample = st.checkbox("Or run triage on a 25-row sample from the held-out CrisisBench test set", value=True)

        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample and Path("data/processed/test.parquet").exists():
            batch_df = pd.read_parquet("data/processed/test.parquet").head(25)[["text", "event"]]

        if batch_df is not None:
            if "text" not in batch_df.columns:
                st.error("CSV must contain a `text` column.")
            else:
                preds = [predictor.predict(str(t)) for t in batch_df["text"]]
                out_df = batch_df.copy()
                out_df["bilstm_label"] = [p["bilstm_label"] for p in preds]
                out_df["crisis_prob"] = [p["bilstm_prob"] for p in preds]
                out_df["severity"] = [p["severity"] for p in preds]
                out_df["top_triggers"] = [
                    ", ".join(tok for tok, _ in p["top_trigger_tokens"][:3]) for p in preds
                ]
                out_df = out_df.sort_values("crisis_prob", ascending=False).reset_index(drop=True)
                st.dataframe(out_df, width="stretch")
                st.download_button(
                    "Download Triaged Results CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="crisislens_triage_results.csv",
                    mime="text/csv",
                )

    with tab3:
        st.subheader(f"Held-Out Test Set Metrics ({eda['splits']['test']:,} tweets)")
        metrics_df = pd.DataFrame.from_dict(metrics, orient="index")
        st.dataframe(metrics_df.style.highlight_max(axis=0, color="#d4edda"), width="stretch")

        st.markdown(
            f"**Dataset ({eda['dataset_name']}):** {eda['raw_rows']:,} raw tweets -> "
            f"{eda['deduplicated_rows']:,} clean unique tweets "
            f"(Train: {eda['splits']['train']:,} | Val: {eda['splits']['val']:,} | Test: {eda['splits']['test']:,})."
        )

        chart_files = [
            ("outputs/io_snapshots.png", "Live Input & Output Snapshots"),
            ("outputs/model_comparison.png", "Model Performance Comparison"),
            ("outputs/bilstm_training_curves.png", "Bi-LSTM Training & Validation Curves"),
            ("outputs/confusion_matrices.png", "Confusion Matrices (Baseline vs. Bi-LSTM)"),
            ("outputs/roc_curves.png", "ROC Curves"),
            ("outputs/eda_overview.png", "Exploratory Data Analysis"),
        ]
        for path, caption in chart_files:
            if Path(path).exists():
                render_local_image(path, caption)


if __name__ == "__main__":
    main()
