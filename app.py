import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
SHORT_LABELS = ["Bearish", "Bullish", "Neutral"]
SIGNAL_MAP = {"Bearish": "SELL / RISK", "Bullish": "BUY / POSITIVE", "Neutral": "HOLD / INFO"}
ARTIFACT_PATH = "artifacts/tfidf_logreg_sentiment.joblib"

# Measured benchmark results from held-out test split (n=1,767 deduplicated headlines)
BENCHMARK_MODELS = pd.DataFrame([
    {"Model": "Hybrid Cascade (τ=0.72)", "Accuracy": 0.8161, "Macro-F1": 0.7729, "Weighted-F1": 0.8189, "Log Loss": 0.5301, "ms / 1k Headlines": 9265.5},
    {"Model": "TF-IDF + LogisticRegression (C=5.0)", "Accuracy": 0.8263, "Macro-F1": 0.7703, "Weighted-F1": 0.8267, "Log Loss": 0.4988, "ms / 1k Headlines": 104.0},
    {"Model": "TF-IDF + LightGBM", "Accuracy": 0.7595, "Macro-F1": 0.6810, "Weighted-F1": 0.7633, "Log Loss": 0.6337, "ms / 1k Headlines": 46.8},
    {"Model": "ProsusAI/FinBERT (Zero-Shot)", "Accuracy": 0.7136, "Macro-F1": 0.6709, "Weighted-F1": 0.7226, "Log Loss": 0.7243, "ms / 1k Headlines": 25859.9},
])

BENCHMARK_SLICES = pd.DataFrame([
    {"Slice": "All Test (n=1,767)", "TF-IDF + LogReg": 0.7703, "TF-IDF + LightGBM": 0.6810, "FinBERT (Zero-Shot)": 0.6709, "Hybrid Cascade (τ=0.72)": 0.7729},
    {"Slice": "Numerical / Earnings (n=837)", "TF-IDF + LogReg": 0.8182, "TF-IDF + LightGBM": 0.7376, "FinBERT (Zero-Shot)": 0.7108, "Hybrid Cascade (τ=0.72)": 0.8074},
    {"Slice": "Contrast / Negation (n=76)", "TF-IDF + LogReg": 0.6756, "TF-IDF + LightGBM": 0.6465, "FinBERT (Zero-Shot)": 0.6010, "Hybrid Cascade (τ=0.72)": 0.7378},
    {"Slice": "Short <=8 words (n=437)", "TF-IDF + LogReg": 0.8282, "TF-IDF + LightGBM": 0.7437, "FinBERT (Zero-Shot)": 0.6921, "Hybrid Cascade (τ=0.72)": 0.8165},
])

PRECISION_COVERAGE = pd.DataFrame([
    {"Threshold": 0.40, "Coverage (%)": 99.0, "TF-IDF + LogReg Precision (%)": 71.8, "Hybrid Cascade Precision (%)": 69.6, "FinBERT Zero-Shot Precision (%)": 54.7},
    {"Threshold": 0.50, "Coverage (%)": 90.7, "TF-IDF + LogReg Precision (%)": 75.3, "Hybrid Cascade Precision (%)": 70.2, "FinBERT Zero-Shot Precision (%)": 55.1},
    {"Threshold": 0.60, "Coverage (%)": 79.2, "TF-IDF + LogReg Precision (%)": 80.6, "Hybrid Cascade Precision (%)": 71.9, "FinBERT Zero-Shot Precision (%)": 57.1},
    {"Threshold": 0.70, "Coverage (%)": 67.2, "TF-IDF + LogReg Precision (%)": 86.5, "Hybrid Cascade Precision (%)": 74.3, "FinBERT Zero-Shot Precision (%)": 60.3},
    {"Threshold": 0.80, "Coverage (%)": 53.7, "TF-IDF + LogReg Precision (%)": 92.1, "Hybrid Cascade Precision (%)": 79.7, "FinBERT Zero-Shot Precision (%)": 66.0},
    {"Threshold": 0.90, "Coverage (%)": 33.5, "TF-IDF + LogReg Precision (%)": 93.5, "Hybrid Cascade Precision (%)": 83.0, "FinBERT Zero-Shot Precision (%)": 75.1},
])


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", "", str(text))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading & fitting tuned TF-IDF baseline (~5s)...")
def load_or_train_baseline():
    """Load saved joblib artifact if available; otherwise train tuned TF-IDF baseline (C=5.0)."""
    if os.path.exists(ARTIFACT_PATH):
        pipe = joblib.load(ARTIFACT_PATH)
        return pipe, None

    raw_ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    df_all = pd.concat(
        [raw_ds["train"].to_pandas(), raw_ds["validation"].to_pandas()],
        ignore_index=True,
    )
    df_all["clean_text"] = df_all["text"].apply(clean_text)
    df_all = df_all[df_all["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df_all, test_size=0.30, stratify=df_all["label"], random_state=SEED
    )
    _, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    pipe.fit(train_df["clean_text"], train_df["label"])

    t0 = time.perf_counter()
    test_probs = pipe.predict_proba(test_df["clean_text"])
    batch_ms = (time.perf_counter() - t0) * 1000
    test_preds = np.argmax(test_probs, axis=-1)

    metrics = {
        "samples": len(df_all),
        "test_size": len(test_df),
        "accuracy": accuracy_score(test_df["label"], test_preds),
        "macro_f1": f1_score(test_df["label"], test_preds, average="macro"),
        "ms_per_1k": (batch_ms / len(test_df)) * 1000,
    }
    return pipe, metrics


@st.cache_resource(show_spinner="Loading ProsusAI/FinBERT model...")
def load_finbert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    idx_map = {}
    for idx, lbl in model.config.id2label.items():
        low = lbl.lower()
        if "neg" in low:
            idx_map[int(idx)] = 0
        elif "pos" in low:
            idx_map[int(idx)] = 1
        else:
            idx_map[int(idx)] = 2
    return tokenizer, model, idx_map, torch


def predict_finbert_batch(texts):
    tokenizer, model, idx_map, torch = load_finbert()
    t0 = time.perf_counter()
    with torch.no_grad():
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
        raw_probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    aligned = np.zeros_like(raw_probs)
    for raw_i, ds_i in idx_map.items():
        aligned[:, ds_i] = raw_probs[:, raw_i]
    return aligned, elapsed_ms


def explain_tfidf_prediction(pipe: Pipeline, text: str, class_idx: int, top_k: int = 8):
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    x_vec = vec.transform([text])
    feature_names = vec.get_feature_names_out()
    weights = clf.coef_[class_idx]

    nonzero_cols = x_vec.nonzero()[1]
    contributions = [
        (feature_names[col], round(float(x_vec[0, col] * weights[col]), 4))
        for col in nonzero_cols
    ]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return contributions[:top_k]


st.set_page_config(page_title="Financial Sentiment & Signal Router", page_icon="📈", layout="wide")

st.title("📈 Financial News Sentiment & Hybrid Signal Router")
st.caption("Confidence-gated TF-IDF + Logistic Regression baseline (C=5.0) vs. ProsusAI/FinBERT with token-level explainability")

pipe, metrics = load_or_train_baseline()

with st.sidebar:
    st.header("Routing & Evaluation Controls")
    threshold = st.slider(
        "Confidence Threshold (τ)",
        min_value=0.40,
        max_value=0.95,
        value=0.70,
        step=0.05,
        help="At τ=0.70, directional Bearish/Bullish precision reaches 86.5% (vs. 71.8% at τ=0.40). Lower-confidence headlines are flagged for escalation.",
    )
    use_finbert = st.checkbox(
        "Enable Live FinBERT Comparison",
        value=False,
        help="Requires torch + transformers (included in requirements-notebook.txt / Hugging Face Spaces).",
    )
    st.divider()
    st.subheader("Held-Out Test Metrics (Baseline)")
    c1, c2 = st.columns(2)
    c1.metric("Macro-F1", f"{metrics['macro_f1']:.4f}" if metrics else "0.7703")
    c2.metric("Accuracy", f"{metrics['accuracy']:.2%}" if metrics else "82.63%")
    st.metric("5-Fold CV Macro-F1", "0.7261 ± 0.0122")
    st.metric("Throughput Speed", f"{metrics['ms_per_1k']:.1f} ms / 1k" if metrics else "104.0 ms / 1k")
    st.caption("11,778 unique headlines (70/15/15 stratified split)")

EXAMPLES = [
    "$NVDA beats Q3 revenue estimates and raises full-year data center guidance by 18%",
    "Regional bank shares tumble after reporting higher-than-expected loan loss provisions",
    "Margins narrowed slightly despite stronger-than-expected European sales growth",
    "Company announces date for upcoming Q4 earnings conference call",
]

tab_single, tab_batch, tab_bench = st.tabs([
    "🔍 Single Headline & Explainability",
    "📊 Batch Portfolio Screener",
    "📐 Benchmark Results & Hybrid Routing",
])

with tab_single:
    selected_example = st.selectbox("Quick financial test cases:", ["(Custom input)"] + EXAMPLES)
    default_text = EXAMPLES[0] if selected_example == "(Custom input)" else selected_example
    headline = st.text_area(
        "Enter financial headline or news snippet:",
        value=default_text,
        height=90,
        key=f"headline_{selected_example}",
    )

    if st.button("Analyze Signal", type="primary"):
        cleaned = clean_text(headline)
        if not cleaned:
            st.warning("Please enter a non-empty headline.")
        else:
            t0 = time.perf_counter()
            probs = pipe.predict_proba([cleaned])[0]
            lr_ms = (time.perf_counter() - t0) * 1000
            pred_idx = int(np.argmax(probs))
            pred_label = SHORT_LABELS[pred_idx]
            conf = float(probs[pred_idx])
            abstain = conf < threshold

            if abstain:
                st.warning(
                    f"⚠️ **UNCERTAIN (Confidence {conf:.1%} < τ={threshold:.0%})** — "
                    f"Baseline recommends escalating to FinBERT or analyst review. Top raw lean: **{pred_label}**."
                )
            else:
                st.success(
                    f"✅ **Confident Signal: {pred_label} ({SIGNAL_MAP[pred_label]})** — "
                    f"Confidence: **{conf:.1%}** | Latency: **{lr_ms:.2f} ms**"
                )

            col1, col2 = st.columns([1.15, 1])
            with col1:
                st.subheader("Class Probability Distribution")
                prob_df = pd.DataFrame({"Sentiment": SHORT_LABELS, "Probability": probs})
                st.bar_chart(prob_df.set_index("Sentiment"))

            with col2:
                st.subheader(f"Top N-Gram Drivers ({pred_label})")
                contribs = explain_tfidf_prediction(pipe, cleaned, pred_idx)
                if contribs:
                    contrib_df = pd.DataFrame(contribs, columns=["N-gram", "LogReg Contribution"])
                    st.dataframe(contrib_df, width="stretch", hide_index=True)
                else:
                    st.info("No vocabulary n-grams matched in this snippet.")

            if use_finbert:
                try:
                    fb_probs, fb_ms = predict_finbert_batch([cleaned])
                    fb_p = fb_probs[0]
                    fb_idx = int(np.argmax(fb_p))
                    st.divider()
                    st.subheader(f"ProsusAI/FinBERT Benchmark: **{SHORT_LABELS[fb_idx]}** ({fb_p[fb_idx]:.1%}, {fb_ms:.1f} ms)")
                    fb_df = pd.DataFrame({"Sentiment": SHORT_LABELS, "Probability": fb_p})
                    st.bar_chart(fb_df.set_index("Sentiment"))
                except ImportError:
                    st.info("Live FinBERT inference requires `torch` and `transformers` (omitted from `requirements.txt` for fast cloud deployment; see `financial_sentiment_analysis.ipynb` for full GPU/CPU transformer execution).")

with tab_batch:
    st.subheader("Screen Multiple Headlines or Upload a CSV")
    uploaded = st.file_uploader("Optional CSV upload (must contain a text/headline column)", type=["csv"])

    batch_texts = []
    if uploaded is not None:
        up_df = pd.read_csv(uploaded)
        text_col = st.selectbox("Select text column:", up_df.columns.tolist())
        batch_texts = up_df[text_col].dropna().astype(str).tolist()[:500]
    else:
        raw_lines = st.text_area(
            "Or paste one headline per line:",
            value="\n".join(EXAMPLES),
            height=130,
        )
        batch_texts = [line.strip() for line in raw_lines.splitlines() if line.strip()]

    if st.button("Run Batch Screener") and batch_texts:
        cleaned_list = [clean_text(t) for t in batch_texts]
        probs_mat = pipe.predict_proba(cleaned_list)
        pred_ids = np.argmax(probs_mat, axis=-1)
        confs = probs_mat.max(axis=-1)

        out_df = pd.DataFrame({
            "Headline": batch_texts,
            "Raw_Sentiment": [SHORT_LABELS[i] for i in pred_ids],
            "Confidence": np.round(confs, 4),
            "Routed_Decision": [
                SHORT_LABELS[i] if c >= threshold else "ABSTAIN / ESCALATE"
                for i, c in zip(pred_ids, confs)
            ],
            "Signal": [
                SIGNAL_MAP[SHORT_LABELS[i]] if c >= threshold else "REVIEW"
                for i, c in zip(pred_ids, confs)
            ],
        })

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Screened", len(out_df))
        m2.metric("Bullish", int((out_df["Routed_Decision"] == "Bullish").sum()))
        m3.metric("Bearish", int((out_df["Routed_Decision"] == "Bearish").sum()))
        m4.metric("Escalated (< τ)", int((out_df["Routed_Decision"] == "ABSTAIN / ESCALATE").sum()))

        st.dataframe(out_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Screened Signals (CSV)",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="financial_sentiment_signals.csv",
            mime="text/csv",
        )

with tab_bench:
    st.subheader("Held-Out Test Benchmark (1,767 Deduplicated Headlines)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Overall Macro-F1", "0.7729", "Hybrid Cascade")
    k2.metric("Contrast Slice Boost", "+0.0622", "0.6756 -> 0.7378 F1")
    k3.metric("Alert Precision @ τ=0.80", "92.1%", "53.7% Coverage")
    k4.metric("Hybrid vs FinBERT Speedup", "2.8× faster", "Only 35.4% escalated")

    st.dataframe(
        BENCHMARK_MODELS.style.format({
            "Accuracy": "{:.4f}",
            "Macro-F1": "{:.4f}",
            "Weighted-F1": "{:.4f}",
            "Log Loss": "{:.4f}",
            "ms / 1k Headlines": "{:,.1f}",
        }),
        width="stretch",
        hide_index=True,
    )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Directional Alert Precision vs. Threshold (τ)")
        chart_df = PRECISION_COVERAGE.set_index("Threshold")[[
            "TF-IDF + LogReg Precision (%)",
            "Hybrid Cascade Precision (%)",
            "FinBERT Zero-Shot Precision (%)",
        ]]
        st.line_chart(chart_df)
        st.caption("Raising τ from 0.40 to 0.80 lifts TF-IDF + LogReg directional precision from 71.8% to 92.1%.")

    with col_c2:
        st.subheader("Hard-Case Slice Macro-F1 Breakdown")
        st.dataframe(
            BENCHMARK_SLICES.style.format({
                "TF-IDF + LogReg": "{:.4f}",
                "TF-IDF + LightGBM": "{:.4f}",
                "FinBERT (Zero-Shot)": "{:.4f}",
                "Hybrid Cascade (τ=0.72)": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption("Zero-shot FinBERT underperforms on short/ticker headlines due to domain shift, while Hybrid Cascade delivers the top Macro-F1 overall and on Contrast/Negation slices.")

    st.markdown("""
### Key Engineering Takeaways
1. **Leakage-Free Hygiene:** Removed `153` duplicate headlines (`11,931 -> 11,778`) before stratified `70/15/15` splitting.
2. **Baseline Discipline:** Tuned `TF-IDF (1-2 n-grams) + LogisticRegression (C=5.0, class_weight='balanced')` reached **0.7703 Macro-F1** (`0.7261 ± 0.0122` across 5-fold CV) and ran **~249× faster** than zero-shot FinBERT on CPU (`104 ms` vs `25,860 ms` per 1k headlines).
3. **Hybrid Cascade Value:** Escalating only the `35.4%` lowest-confidence headlines (`p_max < 0.72`) to FinBERT achieved the highest overall Macro-F1 (**0.7729**) and boosted **Contrast/Negation** slice Macro-F1 from **0.6756 → 0.7378** while cutting transformer inference volume by **64.6%**.
""")
