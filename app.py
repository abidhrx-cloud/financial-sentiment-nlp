import os
import re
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
LABEL_COLORS = {"Bearish": "#d9534f", "Bullish": "#2e8b57", "Neutral": "#3b82f6"}
ARTIFACT_PATH = "artifacts/tfidf_logreg_sentiment.joblib"


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", "", str(text))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading & training baseline sentiment model (~5s)...")
def load_or_train_baseline():
    """Load saved joblib artifact if available; otherwise train fast TF-IDF baseline."""
    if os.path.exists(ARTIFACT_PATH):
        pipe = joblib.load(ARTIFACT_PATH)
        return pipe, None

    raw_ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    df_all = pd.concat(
        [raw_ds["train"].to_pandas(), raw_ds["validation"].to_pandas()],
        ignore_index=True,
    )
    df_all["clean_text"] = df_all["text"].apply(clean_text)
    df_all = df_all.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df_all, test_size=0.30, stratify=df_all["label"], random_state=SEED
    )
    _, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    pipe.fit(train_df["clean_text"], train_df["label"])

    test_preds = pipe.predict(test_df["clean_text"])
    metrics = {
        "samples": len(df_all),
        "test_size": len(test_df),
        "accuracy": accuracy_score(test_df["label"], test_preds),
        "macro_f1": f1_score(test_df["label"], test_preds, average="macro"),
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


def explain_tfidf_prediction(pipe: Pipeline, text: str, class_idx: int, top_k: int = 8):
    """Return top n-grams in the input headline pushing toward/away from class_idx."""
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    x_vec = vec.transform([text])
    feature_names = vec.get_feature_names_out()
    weights = clf.coef_[class_idx]

    nonzero_cols = x_vec.nonzero()[1]
    contributions = [
        (feature_names[col], float(x_vec[0, col] * weights[col]))
        for col in nonzero_cols
    ]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return contributions[:top_k]


st.set_page_config(page_title="Financial News Sentiment NLP", page_icon="📈", layout="wide")

st.title("📈 Financial News Sentiment Analysis")
st.caption("Interpretable TF-IDF + Logistic Regression baseline vs. ProsusAI/FinBERT on financial headlines")

pipe, metrics = load_or_train_baseline()

with st.sidebar:
    st.header("Model Settings")
    use_finbert = st.checkbox(
        "Compare with FinBERT (Transformer)",
        value=False,
        help="Downloads ProsusAI/finbert (~440MB). Best on Hugging Face Spaces or local >=4GB RAM.",
    )
    if metrics:
        st.divider()
        st.subheader("Baseline Test Metrics")
        st.metric("Test Macro-F1", f"{metrics['macro_f1']:.3f}")
        st.metric("Test Accuracy", f"{metrics['accuracy']:.3f}")
        st.caption(f"Unique headlines: {metrics['samples']:,} (Test split: {metrics['test_size']:,})")

EXAMPLES = [
    "$NVDA beats Q3 revenue estimates and raises full-year data center guidance by 18%",
    "Regional bank shares tumble after reporting higher-than-expected loan loss provisions",
    "Company announces date for upcoming Q4 earnings conference call",
    "Margins narrowed slightly despite stronger-than-expected European sales growth",
]

st.subheader("Try a Financial Headline")
col_ex1, col_ex2 = st.columns([3, 1])
with col_ex1:
    selected_example = st.selectbox("Quick examples:", ["(Custom input)"] + EXAMPLES)
default_text = EXAMPLES[0] if selected_example == "(Custom input)" else selected_example
headline = st.text_area(
    "Enter headline or market snippet:",
    value=default_text,
    height=90,
    key=f"headline_{selected_example}",
)

if st.button("Analyze Sentiment", type="primary"):
    cleaned = clean_text(headline)
    if not cleaned:
        st.warning("Please enter a non-empty headline.")
    else:
        probs = pipe.predict_proba([cleaned])[0]
        pred_idx = int(np.argmax(probs))
        pred_label = SHORT_LABELS[pred_idx]

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.markdown(f"### TF-IDF + LogReg Prediction: **{pred_label}**")
            prob_df = pd.DataFrame({"Sentiment": SHORT_LABELS, "Probability": probs})
            st.bar_chart(prob_df.set_index("Sentiment"))

        with col2:
            st.markdown(f"### Top Feature Contributions ({pred_label})")
            contribs = explain_tfidf_prediction(pipe, cleaned, pred_idx)
            if contribs:
                contrib_df = pd.DataFrame(contribs, columns=["N-gram", "Contribution"])
                st.dataframe(contrib_df, use_container_width=True, hide_index=True)
            else:
                st.info("No vocabulary n-grams matched in this snippet.")

        if use_finbert:
            tokenizer, finbert, idx_map, torch = load_finbert()
            with torch.no_grad():
                enc = tokenizer([cleaned], return_tensors="pt", truncation=True, max_length=128)
                raw_probs = torch.softmax(finbert(**enc).logits, dim=-1)[0].numpy()
            aligned_probs = np.zeros(3)
            for raw_i, ds_i in idx_map.items():
                aligned_probs[ds_i] = raw_probs[raw_i]
            fb_idx = int(np.argmax(aligned_probs))
            st.divider()
            st.markdown(f"### ProsusAI/FinBERT Prediction: **{SHORT_LABELS[fb_idx]}**")
            fb_df = pd.DataFrame({"Sentiment": SHORT_LABELS, "Probability": aligned_probs})
            st.bar_chart(fb_df.set_index("Sentiment"))
