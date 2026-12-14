# CrisisLens: Real-Time Disaster & Climate Crisis Classification Using NLP and Bi-LSTM with Additive Attention

[![UN SDG 13](https://img.shields.io/badge/UN%20SDG-13%20Climate%20Action-3F7E44)](https://sdgs.un.org/goals/goal13)
[![UN SDG 11](https://img.shields.io/badge/UN%20SDG-11%20Sustainable%20Cities-FD9D24)](https://sdgs.un.org/goals/goal11)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Bi--LSTM%20%2B%20Attention-EE4C2C)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B)](https://streamlit.io/)

> **Applied Machine Learning Project** aligned with **UN SDG 13 (Climate Action)** and **UN SDG 11 (Sustainable Cities and Communities)** — distinguishing real-time emergency reports on social media from metaphorical or non-disaster posts.

---

## Project Overview

During climate-driven emergencies (flash floods, wildfires, earthquakes, typhoons), social media streams carry vital real-time situational reports alongside figurative noise (e.g., *"my inbox is flooded"* or *"this playlist is straight fire"*). **CrisisLens** provides an end-to-end NLP pipeline comparing classical TF-IDF classifiers against a **PyTorch Bidirectional LSTM with Masked Additive Attention (`DisasterBiLSTM`)**, served through an interactive **Streamlit** triage dashboard with word-level attention explainability.

### Key Features
- **Leakage-Free Data Preparation:** URL/mention/hashtag normalization collapses 7,613 raw tweets into 6,857 deduplicated unique texts before stratified 70/15/15 splitting (`4,799` train / `1,029` val / `1,029` test).
- **Model Benchmarking:** Evaluates **TF-IDF + Naive Bayes**, **TF-IDF + Logistic Regression**, **TF-IDF + Linear SVM**, and **Bi-LSTM + Additive Attention** on identical splits.
- **Explainable Predictions:** Masked additive attention highlights the exact trigger tokens influencing each Bi-LSTM decision and maps confidence into emergency triage tiers (`CRITICAL ALERT`, `HIGH RISK`, `MODERATE WATCH`, `NON-DISASTER`).
- **Interactive Web App & Batch Triage:** Streamlit UI (`app.py`) supports single-post live inspection, baseline comparison, and CSV batch emergency prioritization.

---

## Held-Out Test Set Results (`n = 1,029`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Naive Bayes | 0.7852 | **0.8427** | 0.5779 | 0.6856 | **0.8430** |
| **TF-IDF + Logistic Regression** | 0.7862 | 0.7385 | **0.7314** | **0.7349** | 0.8424 |
| TF-IDF + Linear SVM | **0.7930** | 0.7818 | 0.6787 | 0.7266 | 0.8386 |
| Bi-LSTM + Attention | 0.7668 | 0.7044 | **0.7314** | 0.7176 | 0.8303 |

### Live Input & Output Snapshots
![Live Input and Output Snapshots](outputs/io_snapshots.png)

---

## Repository Structure

```text
.
├── app.py                        # Interactive Streamlit dashboard
├── requirements.txt              # Python dependencies
├── data/
│   ├── raw/disaster_tweets.csv   # Raw Disaster Tweets dataset (7,613 rows)
│   └── processed/                # Leakage-free train/val/test splits & eda_summary.json
├── src/
│   ├── data_loader.py            # Cleaning, deduplication, EDA summary, stratified splits
│   ├── preprocessing.py          # Tweet normalization, Vocabulary builder, PyTorch Dataset
│   ├── models.py                 # TF-IDF baselines & DisasterBiLSTM with AdditiveAttention
│   ├── train.py                  # Full training, evaluation, and matplotlib figure generation
│   └── predict.py                # CrisisPredictor inference engine & IO snapshot generator
├── models/                       # Saved weights, vectorizer, vocabulary, and metrics JSON
├── outputs/                      # Publication-ready EDA, training, ROC, confusion, and IO snapshots
├── docs/
│   └── PROJECT_REPORT.md         # Full academic documentation + LinkedIn/GitHub links section
└── tests/
    └── test_pipeline.py          # Unit tests for preprocessing, Bi-LSTM shapes, and inference
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models & Generate Evaluation Snapshots
```bash
python3 -m src.train
python3 -m src.predict
```

### 3. Launch Interactive Streamlit App
```bash
streamlit run app.py
```

### 4. Run Tests
```bash
pytest -v
```

---

## Documentation & Social Links
- Full Academic Report: [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md)
- GitHub Repository: `<ADD_YOUR_GITHUB_REPO_URL>`
- LinkedIn Project Post: `<ADD_YOUR_LINKEDIN_POST_URL>`
