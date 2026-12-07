# Financial News Sentiment & Hybrid Signal Routing (TF-IDF vs. FinBERT)

An applied NLP & quantitative signal-routing project on **11,778 deduplicated financial news headlines** (`zeroshot/twitter-financial-news-sentiment`) comparing interpretable classical ML baselines (**TF-IDF + Logistic Regression**, **TF-IDF + LightGBM**) against **ProsusAI/FinBERT** and a **Confidence-Routed Hybrid Cascade**.

## Key Findings (Measured on Held-Out Test Split, `n = 1,767`)
- **Leakage-Free Splits & Stability:** Stripped URLs and removed `153` exact duplicate headlines (`11,931 → 11,778`) prior to stratified `70/15/15` splitting; validated baseline stability with **5-fold Stratified CV (`0.7261 ± 0.0122` Macro-F1)**.
- **Domain Shift Caught by Benchmarking:** Tuned `TF-IDF (1–2 n-grams) + Logistic Regression (C=5.0, class_weight="balanced")` achieved **0.7703 Macro-F1** (`82.63%` accuracy) and ran **~249× faster** on CPU than zero-shot `ProsusAI/finbert` (`0.6709 Macro-F1`, trained on formal financial prose rather than short ticker headlines).
- **Hybrid Confidence Cascade (`τ = 0.72`):** Escalating only the **35.4%** lowest-confidence predictions to FinBERT cut transformer calls by **64.6%** (**2.8× speedup**), achieved the top overall Macro-F1 (**0.7729**), and lifted **Contrast/Negation** slice Macro-F1 from **0.6756 → 0.7378**.
- **Precision–Coverage Abstention:** Sweeping confidence threshold `τ` from `0.40 → 0.80` raised directional Bearish/Bullish alert precision on `TF-IDF + LogReg` from **71.8% → 92.1%** (at **53.7%** headline coverage).

## Benchmark Results (`n = 1,767` Test Headlines)
| Model | Accuracy | Macro-F1 | Weighted-F1 | Log Loss | Latency (ms / 1k headlines, CPU) |
|---|---:|---:|---:|---:|---:|
| **Hybrid Cascade (`τ = 0.72`)** | 81.61% | **0.7729** | 0.8189 | 0.5301 | 9,265.5 ms |
| **TF-IDF + Logistic Regression (`C=5.0`)** | **82.63%** | 0.7703 | **0.8267** | **0.4988** | **104.0 ms** |
| TF-IDF + LightGBM | 75.95% | 0.6810 | 0.7633 | 0.6337 | 46.8 ms |
| ProsusAI/FinBERT (Zero-Shot) | 71.36% | 0.6709 | 0.7226 | 0.7243 | 25,859.9 ms |

### Hard-Case Slice Evaluation (Macro-F1)
| Test Slice | TF-IDF + LogReg | TF-IDF + LightGBM | FinBERT (Zero-Shot) | Hybrid Cascade (`τ=0.72`) |
|---|---:|---:|---:|---:|
| All Test (`n = 1,767`) | 0.7703 | 0.6810 | 0.6709 | **0.7729** |
| Numerical / Earnings (`n = 837`) | **0.8182** | 0.7376 | 0.7108 | 0.8074 |
| Contrast / Negation (`n = 76`) | 0.6756 | 0.6465 | 0.6010 | **0.7378** |
| Short `<= 8 words` (`n = 437`) | **0.8282** | 0.7437 | 0.6921 | 0.8165 |

## Quickstart

### 1. Host or Run the Interactive Streamlit App ([app.py](app.py))
`requirements.txt` contains lightweight dependencies so **Streamlit Community Cloud** deploys in ~30 seconds:
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run the Full Notebook with Optional GPU Fine-Tuning (Colab / Jupyter)
```bash
pip install -r requirements-notebook.txt
jupyter notebook financial_sentiment_analysis.ipynb
```
*(In Google Colab, switch to a **T4 GPU** and set `RUN_FINETUNE = True` in Section 5.1 to fine-tune FinBERT on the training split.)*

## Resume Bullets
- *Built a financial news sentiment and confidence-routed hybrid NLP pipeline (`TF-IDF + Logistic Regression` → `ProsusAI/FinBERT`) across 11,778 deduplicated headlines, achieving **0.7729 Macro-F1** and **82.63% baseline accuracy** (`0.7261 ± 0.0122` 5-fold CV).*
- *Implemented confidence-abstention thresholding (`τ=0.80`) and hard-case slice evaluation, boosting directional alert precision from **71.8% → 92.1%**, cutting transformer inference volume by **64.6%**, and improving Contrast/Negation slice Macro-F1 from **0.6756 → 0.7378**; deployed live via Streamlit.*
