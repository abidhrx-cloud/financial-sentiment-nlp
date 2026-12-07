# Financial News Sentiment & Hybrid Signal Routing (TF-IDF vs. FinBERT)

An applied NLP & quantitative signal-routing project on financial news headlines comparing interpretable classical ML baselines (**TF-IDF + Logistic Regression**, **TF-IDF + LightGBM**) against a domain-pretrained transformer (**ProsusAI/FinBERT**).

## What Makes This Project Production-Grade
- **Leakage-Free Hygiene & Stratified CV:** Strips URLs, deduplicates identical headlines before splitting (`70/15/15`), and validates baseline stability via **5-fold Stratified Cross-Validation**.
- **Imbalance-Aware Optimization:** Addresses ~65% Neutral class skew using `class_weight="balanced"`, optimizing on **Macro-F1** and **Log Loss** rather than misleading accuracy.
- **Confidence-Routed Hybrid Cascade:** Routes high-confidence headlines (`p_max >= τ`) through sub-millisecond TF-IDF and escalates only uncertain headlines (`p_max < τ`) to FinBERT—measuring the exact **Latency vs. Macro-F1** speedup.
- **Precision–Coverage Curve:** Sweeps confidence thresholds (`0.40 -> 0.90`) to quantify directional Bearish/Bullish alert precision against headline coverage.
- **Hard-Case Slice & Error Analysis:** Isolates test performance across **Numerical/Earnings**, **Contrast/Negation**, and **Short Ticker** slices, plus inspects highest-confidence misclassifications.
- **Interactive Streamlit App ([app.py](app.py)):** Live single-headline token explainability, confidence abstention threshold slider, and batch CSV portfolio screener.

## Quickstart

### 1. Run the Full Analysis Notebook (Google Colab or Jupyter)
1. Upload `financial_sentiment_analysis.ipynb` to [Google Colab](https://colab.research.google.com).
2. Uncomment the `%pip install` cell at the top.
3. *(Optional)* Switch to **Runtime → Change runtime type → T4 GPU** and set `RUN_FINETUNE = True` in Section 5.1 to fine-tune FinBERT (~2 min).
4. Click **Runtime → Run all** and record your measured benchmark table in the section below.

### 2. Host the Interactive App Free (Streamlit Community Cloud)
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → select your repo, branch `main`, and main file `app.py`.
3. Click **Deploy**.

### 3. Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Benchmark Results *(fill in after running the notebook)*
| Model | Accuracy | Macro-F1 | Log Loss | Latency (ms / 1k headlines) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | `[XX.X%]` | `[0.XXX]` | `[0.XXX]` | `[X.X ms]` |
| TF-IDF + LightGBM | `[XX.X%]` | `[0.XXX]` | `[0.XXX]` | `[X.X ms]` |
| FinBERT (Zero-Shot) | `[XX.X%]` | `[0.XXX]` | `[0.XXX]` | `[X,XXX ms]` |
| Hybrid Cascade (`τ=0.72`) | `[XX.X%]` | `[0.XXX]` | `[0.XXX]` | `[XXX ms]` |

## Resume Bullet Templates
- *Built a financial news sentiment and confidence-routed hybrid NLP pipeline (`TF-IDF + Logistic Regression/LightGBM` → `FinBERT`) on deduplicated headlines with 5-fold stratified CV, Macro-F1 tuning, and Log Loss calibration.*
- *Designed a confidence-abstention cascade and hard-case slice evaluation (numerical earnings, contrast/negation), improving directional alert precision to `[XX.X%]` while cutting transformer inference volume by `[XX%]`.*
