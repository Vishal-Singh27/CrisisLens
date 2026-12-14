# CrisisLens: Large-Scale Disaster & Climate Crisis Detection from Social Media Streams Using NLP and Bi-LSTM with Additive Attention

---

## 1. Title
**CrisisLens: Large-Scale Disaster & Climate Crisis Detection from Social Media Streams Using Natural Language Processing and Bidirectional LSTM with Additive Attention (UN SDG 13 & SDG 11)**

### Collaborators
| Name | Registration Number |
| :--- | :---: |
| **Vishal Singh** | `25225028` |
| **Shradha Verma** | `25225021` |
| **Yasmin Devaragattu** | `25225010` |

---

## 2. Abstract
Climate-induced hazards such as earthquakes, hurricanes, flash floods, typhoons, and wildfires generate massive real-time surges of citizen-reported posts on social media. While emergency responders can leverage these streams for rapid situational awareness—directly supporting **United Nations Sustainable Development Goal 13 (Climate Action)** and **SDG 11 (Sustainable Cities and Communities)**—conventional keyword filtering suffers from high false-positive rates caused by figurative expressions (e.g., *"inbox flooded with unread emails"* or *"playlist is straight fire"*).

This project presents **CrisisLens**, an end-to-end applied machine learning and deep learning NLP pipeline trained on **156,899 labeled disaster tweets** from **QCRI/CrisisBench-English** (aggregating CrisisLexT6, CrisisLexT26, CrisisMMD, CrisisNLP, and FigureEight disaster collections across major global hazards). After URL/mention/hashtag normalization and cross-split deduplication, **`156,847` unique tweets** are evaluated across **`109,765` training**, **`16,001` validation**, and **`31,081` held-out test** samples. We benchmark three sparse $n$-gram TF-IDF baselines (Multinomial Naive Bayes, Logistic Regression, and Calibrated Linear SVM) against a **2-layer PyTorch Bidirectional LSTM with Masked Additive Attention (`DisasterBiLSTM`)**. On the `31,081`-tweet unseen test set, **Bi-LSTM + Attention** achieves the highest overall performance across **Accuracy (`0.8663`)**, **F1-Score (`0.8876`)**, and **ROC-AUC (`0.9345`)**, while outperforming TF-IDF baselines on metaphorical disambiguation and providing token-level attention explainability. The working application is deployed live via **Streamlit Community Cloud** at **https://crisis-lens.streamlit.app/**.

---

## 3. Introduction

### 3.1 Motivation & UN SDG Alignment
Climate-related and geophysical disasters disproportionately impact urban infrastructure and vulnerable communities, making early warning systems and rapid crisis response essential targets under:
- **SDG 13 — Climate Action (Targets 13.1 & 13.3):** *Strengthen resilience and adaptive capacity to climate-related hazards and natural disasters; improve early warning.*
- **SDG 11 — Sustainable Cities and Communities (Target 11.5):** *Significantly reduce the number of deaths and people affected by disasters, including water-related disasters.*

During the opening minutes of a crisis, eyewitness social feeds frequently carry actionable intelligence—blocked roads, rising water levels, structural collapses, and evacuation orders—well before formal dispatch bulletins are issued. Filtering informative crisis updates from background chatter and metaphorical usage requires models that capture sequential context rather than isolated keywords.

### 3.2 Problem Statement
Given a short, noisy social media post $x$, learn a binary classifier $f(x) \rightarrow \hat{y} \in \{0, 1\}$ that distinguishes actionable **Informative Crisis** reports ($y = 1$) from **Not Informative** or figurative posts ($y = 0$), outputting calibrated crisis probabilities, triage severity tiers, and word-level attention weights for responder verification.

---

## 4. Objectives
1. **Curate a Large-Scale Multi-Event Corpus:** Ingest `156,899` tweets from `QCRI/CrisisBench-english`, normalize social media artifacts, and enforce zero cross-split text leakage.
2. **Benchmark Classical NLP vs. Deep Sequence Modeling:** Compare TF-IDF $n$-gram classifiers (Naive Bayes, Logistic Regression, Linear SVM) against a 2-layer Bi-LSTM with Masked Additive Attention on identical splits.
3. **Provide Attention-Based Explainability:** Visualize word-level attention weights and emergency severity levels (`CRITICAL ALERT`, `HIGH RISK`, `MODERATE WATCH`, `NON-CRISIS`).
4. **Deploy an Interactive Triage Web Application:** Build and deploy a Streamlit interface supporting real-time single-tweet inspection and CSV batch emergency prioritization.
5. **Maintain Reproducible Open-Source Engineering:** Package modular code, unit tests, saved artifacts, and academic documentation in a structured Git repository for GitHub and LinkedIn publication.

---

## 5. Methodology

### 5.1 Large-Scale Dataset & Exploratory Data Analysis
We use the **QCRI/CrisisBench-English (Informativeness)** corpus (`data/raw/crisisbench/`), totaling **`156,899` tweets** across 10 benchmark sources (`crisislext6`, `drd-figureeight-multimedia`, `crisisnlp-volunteers`, `crisisnlp-cf`, `crisismmd`, `crisislext26`, `dsm-cf`, `aidr_system`, `iscram13`, `swdm13`) and global events including the **2015 Nepal Earthquake** (`11,020` tweets), **2012 Hurricane Sandy** (`8,893`), **2013 Oklahoma Tornado** (`8,809`), **2013 Alberta Floods** (`8,724`), **2014 Typhoon Hagupit** (`7,290`), **2013 Queensland Floods** (`6,554`), and **Hurricanes Irma & Harvey**.

In `src/data_loader.py`, tweets are normalized before deduplication across splits (`train`, `val`, `test`) so no cleaned text in `val` or `test` appears in `train`:
- **Raw rows:** `156,899`
- **Clean unique rows:** `156,847` (`94,019` informative crisis / `62,828` not informative)
- **Splits:** `109,765` training | `16,001` validation | `31,081` held-out test
- **Tweet length statistics:** Mean `15.74` words (`106.26` chars), 99th percentile `39` words.

![Exploratory Data Analysis Overview](../outputs/eda_overview.png)

### 5.2 NLP Preprocessing & Vocabulary Construction
Implemented in `src/preprocessing.py`:
1. HTML entity unescaping (`&amp;` $\rightarrow$ `&`).
2. URL replacement with `<url>` and user mention replacement with `<user>`.
3. Hashtag symbol removal (`#RubyPH` $\rightarrow$ `rubyph`) to preserve semantic tokens.
4. Lowercasing and regex tokenization (`<url>|<user>|[a-z0-9]+(?:'[a-z]+)?`).
5. **Leakage-free vocabulary:** Built solely from the `109,765` training tweets (`min_freq=3`, `max_size=25000`), producing **`22,866` tokens** including `<pad>` (`0`) and `<unk>` (`1`), padded/truncated to `max_len=56`.

### 5.3 Model Architectures

#### Classical TF-IDF Baselines (`src/models.py`)
All three baselines use `TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, sublinear_tf=True)`:
- **TF-IDF + Multinomial Naive Bayes** ($\alpha = 0.5$)
- **TF-IDF + Logistic Regression** ($C = 1.5$, balanced class weights)
- **TF-IDF + Calibrated Linear SVM** ($C = 0.5$, balanced class weights, 3-fold Platt scaling)

#### PyTorch Bi-LSTM with Masked Additive Attention (`DisasterBiLSTM`)
1. **Embedding Layer:** 128-dimensional learned embeddings (`padding_idx=0`) with dropout (`0.28`).
2. **Bidirectional LSTM:** 2-layer Bi-LSTM (`hidden_dim=128`, bidirectional $\rightarrow 256$-dim contextual states $h_t$, inter-layer dropout `0.35`).
3. **Masked Additive Attention:** Projects $e_t = \tanh(W_p h_t + b_p)$ and scalar scores $s_t = v^\top e_t$, masking `<pad>` positions to $-10^9$ before softmax:
   $$\alpha_t = \frac{\exp(s_t)}{\sum_{k=1}^{T} \exp(s_k)}, \quad c = \sum_{t=1}^{T} \alpha_t h_t$$
4. **Classification Head:** `LayerNorm(256) -> Dropout(0.35) -> Linear(256, 64) -> ReLU -> Dropout(0.245) -> Linear(64, 1)`.
5. **Training Setup:** `BCEWithLogitsLoss` with positive class weight (`num_neg / num_pos`), `AdamW` (`lr=1.5e-3`, `weight_decay=2e-4`), gradient clipping (`1.0`), `ReduceLROnPlateau`, batch size `256` on Apple Silicon (`mps`), and best checkpoint selection on Validation F1-score (**Best Epoch: 7**, Val F1 = `0.8849`, Val Acc = `0.8626`).

---

## 6. Results (Including Input & Output Snapshots)

### 6.1 Training & Convergence Dynamics
Training on `109,765` tweets allowed the 2-layer Bi-LSTM to generalize strongly, climbing from `0.8496` Val F1 at Epoch 1 to **`0.8849` Val F1 (`0.8626` Val Acc)** at Epoch 7 with early stopping at Epoch 10.

![Bi-LSTM Training and Validation Curves](../outputs/bilstm_training_curves.png)

### 6.2 Quantitative Comparison on Held-Out Test Set (`n = 31,081` tweets)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Naive Bayes | 0.8226 | 0.8444 | 0.8629 | 0.8535 | 0.9001 |
| TF-IDF + Logistic Regression | 0.8587 | **0.9070** | 0.8513 | 0.8783 | 0.9323 |
| TF-IDF + Linear SVM | 0.8639 | 0.8835 | **0.8902** | 0.8868 | 0.9311 |
| **Bi-LSTM + Attention** | **0.8663** | 0.8936 | 0.8817 | **0.8876** | **0.9345** |

![Test Set Model Comparison](../outputs/model_comparison.png)

![Confusion Matrices](../outputs/confusion_matrices.png)

![ROC Curves](../outputs/roc_curves.png)

### 6.3 Input and Output Snapshots (Live Model Inference)
Below are live predictions generated by `src/predict.py`, showing raw inputs, attention-weighted trigger words, triage severity, and TF-IDF baseline comparison:

![Live Input and Output Snapshots](../outputs/io_snapshots.png)

| # | Input Text (Summary) | Bi-LSTM Prediction | Probability & Severity | Top Attention Tokens | TF-IDF LogReg |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | *"Flash flood warning issued near Riverside Bridge; water rising rapidly..."* | **Informative Crisis** | `99.26%` (`CRITICAL ALERT`) | `flood` (0.12), `flash` (0.09), `near` (0.09), `issued` (0.08) | `99.21%` |
| 2 | *"13,000 residents receive wildfire evacuation orders in Northern California..."* | **Informative Crisis** | `99.04%` (`CRITICAL ALERT`) | `engulfs` (0.12), `highway` (0.10), `residents` (0.10), `wildfire` (0.09) | `93.97%` |
| 3 | *"Magnitude 6.2 earthquake hits coastal town, multiple buildings damaged..."* | **Informative Crisis** | `99.55%` (`CRITICAL ALERT`) | `magnitude` (0.12), `earthquake` (0.11), `damaged` (0.10), `hits` (0.09) | `99.41%` |
| 4 | *"My inbox is completely flooded with unread emails after taking two days off lol"* | **Not Informative** | `17.66%` (`NON-CRISIS`) | `flooded` (0.40), `completely` (0.13), `with` (0.06), `my` (0.05) | `57.80%` *(FP)* |
| 5 | *"Just dropped my new playlist and every single track is straight fire!! #music"* | **Not Informative** | `1.31%` (`NON-CRISIS`) | `fire` (0.24), `music` (0.18), `straight` (0.10), `is` (0.06) | `6.47%` |
| 6 | *"Watching a disaster movie tonight with way too much popcorn on the couch."* | **Not Informative** | `28.38%` (`NON-CRISIS`) | `disaster` (0.28), `couch` (0.10), `a` (0.09), `watching` (0.08) | `11.83%` |

### 6.4 Key Findings
- **Impact of Data Scale:** Training on `156,847` CrisisBench tweets allowed the 2-layer Bi-LSTM + Attention model to reach **`0.8876` F1** and **`0.9345` ROC-AUC** on `31,081` unseen test tweets, outperforming all three sparse TF-IDF baselines.
- **Metaphorical Disambiguation (Case #4):** While TF-IDF + Logistic Regression produced a false positive (`57.80%`) on *"My inbox is completely flooded with unread emails..."* due to the keyword `"flooded"`, the Bi-LSTM + Attention model attended to the surrounding non-crisis context and confidently filtered it out (`17.66%`). Similarly, it rejected *"disaster movie tonight"* (`28.38%`) and *"playlist is straight fire"* (`1.31%`), achieving **6/6 accuracy** on live diagnostic inputs.

---

## 7. Interactive Streamlit Application Snapshot & Usage
Live deployment: **https://crisis-lens.streamlit.app/** (or locally via `streamlit run app.py`):
1. **Live Triage & Attention Tab:** Real-time text input, Bi-LSTM vs. TF-IDF comparison, severity badge, and attention-highlighted token pills.
2. **Batch Emergency Triage Tab:** Upload any CSV with a `text` column (or test on the held-out CrisisBench test split) and export sorted crisis alerts.
3. **Evaluation & EDA Tab:** Inspect held-out test metrics (`31,081` tweets) and all generated plots.

---

## 8. Links of the Post
- **GitHub Repository:** https://github.com/Vishal-Singh27/CrisisLens
- **Live Deployed App (Streamlit Cloud):** https://crisis-lens.streamlit.app/
- **LinkedIn Project / Post:** `<PASTE_YOUR_LINKEDIN_PROJECTS_OR_POST_URL>`

---

### Ready-to-Use LinkedIn Project Description / Post Draft
> 🌍 **Applied ML for Climate Action (UN SDG 13 & SDG 11): CrisisLens** 🚨
>
> During earthquakes, wildfires, and flash floods, social media carries vital eyewitness updates—but simple keyword filters drown in noise like *"my inbox is flooded"* or *"this playlist is straight fire."*
>
> Together with **Shradha Verma** and **Yasmin Devaragattu**, I built **CrisisLens**, an NLP & Deep Learning pipeline trained on **156,899 disaster tweets (QCRI/CrisisBench-English)**:
> ✅ Leakage-free text normalization & deduplication (`109,765` train / `16,001` val / `31,081` test tweets)
> ✅ Benchmarked **TF-IDF (Naive Bayes, Logistic Regression, Linear SVM)** against a **PyTorch 2-Layer Bi-LSTM with Masked Additive Attention**
> ✅ **Bi-LSTM + Attention** led all models on `31,081` unseen tweets (**`86.6%` Accuracy | `0.8876` F1 | `0.9345` ROC-AUC**) and correctly filtered figurative language where TF-IDF failed
> ✅ Deployed an interactive **Streamlit** triage dashboard with word-level attention heatmaps & batch CSV scoring
>
> 🔗 **Live App:** https://crisis-lens.streamlit.app/
> 💻 **GitHub Repo:** https://github.com/Vishal-Singh27/CrisisLens
>
> #MachineLearning #NLP #DeepLearning #PyTorch #BiLSTM #SDG13 #ClimateAction #SDG11 #AppliedML #DataScience
