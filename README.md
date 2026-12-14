# CrisisLens: Large-Scale Disaster & Climate Crisis Classification Using NLP and Bi-LSTM with Additive Attention

[![UN SDG 13](https://img.shields.io/badge/UN%20SDG-13%20Climate%20Action-3F7E44)](https://sdgs.un.org/goals/goal13)
[![UN SDG 11](https://img.shields.io/badge/UN%20SDG-11%20Sustainable%20Cities-FD9D24)](https://sdgs.un.org/goals/goal11)
[![Dataset](https://img.shields.io/badge/Corpus-156%2C899%20Crisis%20Tweets-blue)](https://huggingface.co/datasets/QCRI/CrisisBench-english)
[![PyTorch](https://img.shields.io/badge/PyTorch-Bi--LSTM%20%2B%20Attention-EE4C2C)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B)](https://crisis-lens.streamlit.app/)

> **Applied Machine Learning Project** aligned with **UN SDG 13 (Climate Action)** and **UN SDG 11 (Sustainable Cities and Communities)** — trained on **156,899 real-world disaster tweets** from **QCRI/CrisisBench-English** to distinguish actionable emergency reports from metaphorical or non-informative social media posts.

### Collaborators
| Name | Registration No. |
| :--- | :---: |
| **Vishal Singh** | `25225028` |
| **Shradha Verma** | `25225021` |
| **Yasmin Devaragattu** | `25225010` |

---

## Project Overview

During climate-driven emergencies (earthquakes, hurricanes, floods, typhoons, wildfires), social media streams carry vital real-time situational reports alongside figurative noise (e.g., *"my inbox is flooded"* or *"this playlist is straight fire"*). **CrisisLens** benchmarks classical sparse TF-IDF classifiers against a **2-layer PyTorch Bidirectional LSTM with Masked Additive Attention (`DisasterBiLSTM`)** at large scale (`109,765` train / `16,001` val / `31,081` test tweets), served through an interactive **Streamlit** triage dashboard with token-level attention explainability.

### Key Highlights
- **Large-Scale Multi-Disaster Benchmark:** Uses `QCRI/CrisisBench-english` (`156,899` raw tweets aggregating `CrisisLexT6`, `CrisisLexT26`, `CrisisMMD`, `CrisisNLP`, `AIDR`, and `FigureEight` across global hazards including the 2015 Nepal Earthquake, Hurricane Sandy, Hurricane Harvey/Irma/Maria, Alberta & Queensland Floods, and Typhoon Hagupit).
- **Leakage-Free Splits:** URL/mention/hashtag normalization and cross-split deduplication yield `156,847` clean tweets (`109,765` train / `16,001` val / `31,081` test).
- **Bi-LSTM Outperforms Sparse Baselines:** Scaling to 109k+ training tweets enabled **Bi-LSTM + Attention** to achieve the highest Accuracy (**`0.8663`**), F1-Score (**`0.8876`**), and ROC-AUC (**`0.9345`**) on `31,081` unseen test tweets, outperforming TF-IDF baselines on figurative disambiguation.
- **Explainable Predictions & Interactive Dashboard:** Masked additive attention highlights trigger tokens and assigns triage tiers (`CRITICAL ALERT`, `HIGH RISK`, `MODERATE WATCH`, `NON-CRISIS`).

---

## Held-Out Test Set Results (`n = 31,081` tweets)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Naive Bayes | 0.8226 | 0.8444 | 0.8629 | 0.8535 | 0.9001 |
| TF-IDF + Logistic Regression | 0.8587 | **0.9070** | 0.8513 | 0.8783 | 0.9323 |
| TF-IDF + Linear SVM | 0.8639 | 0.8835 | **0.8902** | 0.8868 | 0.9311 |
| **Bi-LSTM + Attention** | **0.8663** | 0.8936 | 0.8817 | **0.8876** | **0.9345** |

### Live Input & Output Snapshots
![Live Input and Output Snapshots](outputs/io_snapshots.png)

---

## Repository Structure

```text
.
├── app.py                              # Interactive Streamlit triage dashboard
├── requirements.txt                    # Python dependencies
├── pytest.ini                          # Pytest configuration
├── data/
│   ├── raw/crisisbench/                # CrisisBench-English train/dev/test parquet files (156,899 rows)
│   └── processed/                      # Leakage-free parquet splits & eda_summary.json
├── src/
│   ├── data_loader.py                  # Auto-download, leakage-free deduplication & EDA summary
│   ├── preprocessing.py                # Tweet normalization, Vocabulary builder, PyTorch Dataset
│   ├── models.py                       # TF-IDF baselines & DisasterBiLSTM with AdditiveAttention
│   ├── train.py                        # Training, evaluation, and matplotlib visualization pipeline
│   └── predict.py                      # CrisisPredictor inference engine & IO snapshot generator
├── models/                             # Saved Bi-LSTM weights, TF-IDF vectorizer, vocab, metrics JSON
├── outputs/                            # EDA, training curves, ROC, confusion matrices & IO snapshots
├── docs/
│   └── PROJECT_REPORT.md               # Complete academic documentation + post links template
└── tests/
    └── test_pipeline.py                # Unit tests for preprocessing, Bi-LSTM, and inference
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
- Live Streamlit App: https://crisis-lens.streamlit.app/
- GitHub Repository: https://github.com/Vishal-Singh27/CrisisLens
- LinkedIn Project / Post: `<ADD_YOUR_LINKEDIN_PROJECTS_OR_POST_URL>`
