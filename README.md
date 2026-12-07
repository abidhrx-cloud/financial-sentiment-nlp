# Financial News Sentiment Analysis: TF-IDF Baselines vs. FinBERT

An end-to-end NLP classification and benchmarking project comparing interpretable classical machine learning baselines (**TF-IDF + Logistic Regression**, **TF-IDF + LightGBM**) against a domain-pretrained financial transformer (**ProsusAI/FinBERT**) on real financial news headlines.

## Project Highlights
- **Leakage-free Stratified Splits:** Deduplicated financial news headlines (`zeroshot/twitter-financial-news-sentiment`) split 70/15/15 (Train/Val/Test) with stratification.
- **Imbalance-Aware Evaluation:** Optimized on **Macro-F1** (not misleading raw accuracy) using class-balanced training weights.
- **Interpretable Baselines vs. Transformer:** Tuned TF-IDF n-gram Logistic Regression and LightGBM benchmarked against zero-shot and optional fine-tuned `ProsusAI/finbert`.
- **Explainability & Error Analysis:** Top positive/negative n-gram coefficient inspection, normalized confusion matrices, and qualitative error analysis of misclassified headlines.

## Quickstart (Google Colab or Local Jupyter)

### Option 1: Google Colab (Recommended — zero local Python setup)
1. Upload `financial_sentiment_analysis.ipynb` to [Google Colab](https://colab.research.google.com).
2. Uncomment the `%pip install` cell at the top of the notebook.
3. (Optional) Enable **Runtime → Change runtime type → T4 GPU** and set `RUN_FINETUNE = True` in Section 5.1 to fine-tune FinBERT (~2 min).
4. Click **Runtime → Run all**.

### Option 2: Local Jupyter
```bash
pip install -r requirements.txt
jupyter notebook financial_sentiment_analysis.ipynb
```

### Option 3: Host Live Demo (Free on Streamlit Community Cloud)
1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo and set main file to `app.py`.
3. Click **Deploy** — `app.py` automatically caches and trains the TF-IDF baseline on startup (and includes an optional toggle for FinBERT comparison on ≥4GB RAM hosts like Hugging Face Spaces).

## Resume Bullet Templates (fill in your measured results after running)
- *Built an end-to-end financial news sentiment NLP pipeline benchmarking TF-IDF (Logistic Regression, LightGBM) against fine-tuned FinBERT across 3 sentiment classes on deduplicated, stratified splits.*
- *Improved minority-class performance under ~65% Neutral class imbalance using `class_weight="balanced"` and Macro-F1 hyperparameter tuning, achieving `[XX.X%]` Macro-F1 and `[XX.X%]` accuracy alongside n-gram feature explainability and error analysis.*
