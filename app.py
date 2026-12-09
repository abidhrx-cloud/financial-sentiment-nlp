import html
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
LABEL_HEX = {"Bearish": "#b91c1c", "Bullish": "#15803d", "Neutral": "#475569"}
LABEL_BG = {"Bearish": "#fef2f2", "Bullish": "#f0fdf4", "Neutral": "#f8fafc"}
ARTIFACT_PATH = "artifacts/tfidf_logreg_sentiment.joblib"

BENCHMARK_MODELS = [
    {"model": "Hybrid Cascade (tau=0.72)", "badge": "Top Macro-F1", "acc": "81.61%", "f1": "0.7729", "wf1": "0.8189", "loss": "0.5301", "lat": "9,265.5 ms"},
    {"model": "TF-IDF + LogisticRegression (C=5.0)", "badge": "Best Speed & Cal", "acc": "82.63%", "f1": "0.7703", "wf1": "0.8267", "loss": "0.4988", "lat": "104.0 ms"},
    {"model": "TF-IDF + LightGBM", "badge": "Tree Baseline", "acc": "75.95%", "f1": "0.6810", "wf1": "0.7633", "loss": "0.6337", "lat": "46.8 ms"},
    {"model": "ProsusAI/FinBERT (Zero-Shot)", "badge": "Domain Shift", "acc": "71.36%", "f1": "0.6709", "wf1": "0.7226", "loss": "0.7243", "lat": "25,859.9 ms"},
]

BENCHMARK_SLICES = [
    {"slice": "All Test Headlines (n=1,767)", "lr": "0.7703", "lgbm": "0.6810", "fb": "0.6709", "hyb": "0.7729", "best": "hyb"},
    {"slice": "Numerical / Earnings (n=837)", "lr": "0.8182", "lgbm": "0.7376", "fb": "0.7108", "hyb": "0.8074", "best": "lr"},
    {"slice": "Contrast / Negation (n=76)", "lr": "0.6756", "lgbm": "0.6465", "fb": "0.6010", "hyb": "0.7378", "best": "hyb"},
    {"slice": "Short <= 8 Words (n=437)", "lr": "0.8282", "lgbm": "0.7437", "fb": "0.6921", "hyb": "0.8165", "best": "lr"},
]

PRECISION_POINTS = [
    (0.40, 99.0, 71.8, 69.6, 54.7),
    (0.50, 90.7, 75.3, 70.2, 55.1),
    (0.60, 79.2, 80.6, 71.9, 57.1),
    (0.70, 67.2, 86.5, 74.3, 60.3),
    (0.80, 53.7, 92.1, 79.7, 66.0),
    (0.90, 33.5, 93.5, 83.0, 75.1),
]


def inject_design_system():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;0,6..72,700;1,6..72,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
          --canvas: #f7f5f0;
          --card: #ffffff;
          --subtle: #f1ede4;
          --ink: #18181b;
          --muted: #64615b;
          --border: #e5e0d5;
          --accent: #c2410c;
          --teal: #0f766e;
          --green: #15803d;
          --red: #b91c1c;
          --amber: #b45309;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          color-scheme: light !important;
          background-color: var(--canvas) !important;
          color: var(--ink) !important;
          font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
        }
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
        .stRadio label, .stRadio span, .stCheckbox label, .stCheckbox span,
        .stMarkdown p, .stMarkdown li, [data-testid="stSlider"] div {
          color: var(--ink) !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
          background-color: #ffffff !important;
          color: var(--ink) !important;
          border: 1px solid var(--border) !important;
        }
        ul[role="listbox"] li { color: var(--ink) !important; }
        [data-testid="stFileUploaderDropzone"] {
          background-color: var(--card) !important;
          border: 1.5px dashed #b8b1a3 !important;
          color: var(--ink) !important;
        }
        [data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
        [data-testid="collapsedControl"] { display: none !important; }

        .block-container {
          max-width: 1140px;
          padding-top: 1.8rem !important;
          padding-bottom: 3rem !important;
        }

        h1, h2, h3 {
          font-family: 'Newsreader', Georgia, serif !important;
          color: var(--ink);
          letter-spacing: -0.02em;
        }

        /* Top navigation strip */
        .topbar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding-bottom: 1rem;
          margin-bottom: 1.25rem;
          border-bottom: 1px solid var(--border);
          flex-wrap: wrap;
          gap: 0.75rem;
        }
        .brand-wrap { display: flex; align-items: baseline; gap: 0.75rem; }
        .brand-name {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.65rem;
          font-weight: 700;
          color: var(--ink);
          letter-spacing: -0.02em;
        }
        .brand-sub {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 0.14em;
        }
        .status-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.45rem;
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 999px;
          padding: 0.32rem 0.85rem;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.72rem;
          color: var(--ink);
          box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }
        .status-dot {
          width: 7px; height: 7px; border-radius: 50%; background: var(--green);
          display: inline-block;
        }

        /* Segmented Tabs */
        [data-baseweb="tab-list"] {
          background: var(--subtle);
          padding: 4px;
          border-radius: 10px;
          border: 1px solid var(--border);
          gap: 4px;
          margin-bottom: 1.25rem;
          width: fit-content;
        }
        [data-baseweb="tab"] {
          background: transparent !important;
          border-radius: 7px !important;
          padding: 0.45rem 1.05rem !important;
          font-family: 'Plus Jakarta Sans', sans-serif !important;
          font-size: 0.86rem !important;
          font-weight: 600 !important;
          color: var(--muted) !important;
          border: none !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
          background: var(--card) !important;
          color: var(--ink) !important;
          box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

        /* Clean Inputs */
        .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div {
          background-color: var(--card) !important;
          border: 1px solid var(--border) !important;
          border-radius: 10px !important;
          font-family: 'Plus Jakarta Sans', sans-serif !important;
          color: var(--ink) !important;
          box-shadow: 0 1px 2px rgba(0,0,0,0.02);
        }
        [data-baseweb="select"] span, [data-baseweb="select"] div,
        [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stThumbValue"] {
          color: var(--ink) !important;
        }
        .stButton > button:not([kind="primary"]) {
          background-color: var(--card) !important;
          color: var(--ink) !important;
          border: 1px solid var(--border) !important;
        }
        .stTextArea textarea:focus {
          border-color: var(--accent) !important;
          box-shadow: 0 0 0 2px rgba(194,65,12,0.12) !important;
        }

        /* Primary Button */
        .stButton > button[kind="primary"] {
          background: var(--ink);
          color: #ffffff;
          border: none;
          border-radius: 8px;
          font-weight: 600;
          font-size: 0.85rem;
          padding: 0.55rem 1.25rem;
          box-shadow: 0 1px 3px rgba(0,0,0,0.12);
          transition: all 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
          background: var(--accent);
          transform: translateY(-1px);
        }
        [data-testid="stDownloadButton"] button {
          background: var(--card) !important;
          color: var(--ink) !important;
          border: 1px solid var(--ink) !important;
          border-radius: 8px !important;
          font-weight: 600 !important;
        }

        /* Bento Cards */
        .bento-card {
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 1.15rem 1.25rem;
          box-shadow: 0 1px 2px rgba(0,0,0,0.03), 0 6px 18px rgba(24,24,27,0.03);
          margin-bottom: 1rem;
        }
        .card-kicker {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          text-transform: uppercase;
          letter-spacing: 0.14em;
          color: var(--muted);
          font-weight: 600;
          margin-bottom: 0.65rem;
        }

        /* KPI Row */
        .kpi-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 0.85rem;
          margin-bottom: 1.15rem;
        }
        .kpi-tile {
          background: var(--card);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: 0.9rem 1.05rem;
          box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }
        .kpi-label {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          text-transform: uppercase;
          letter-spacing: 0.1em;
          color: var(--muted);
        }
        .kpi-val {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.65rem;
          font-weight: 700;
          color: var(--ink);
          line-height: 1.15;
          margin: 0.22rem 0 0.12rem 0;
        }
        .kpi-sub {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.71rem;
          color: var(--teal);
        }

        /* Verdict Hero */
        .verdict-card {
          border-radius: 12px;
          padding: 1.1rem 1.25rem;
          border: 1px solid var(--border);
          margin: 0.65rem 0 1rem 0;
        }
        .verdict-badge {
          display: inline-block;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.68rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.12em;
          padding: 0.2rem 0.55rem;
          border-radius: 6px;
          margin-bottom: 0.45rem;
        }
        .verdict-title {
          font-family: 'Newsreader', Georgia, serif;
          font-size: 1.5rem;
          font-weight: 700;
          color: var(--ink);
          margin: 0 0 0.2rem 0;
        }
        .verdict-meta {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.76rem;
          color: var(--muted);
        }

        /* Bars */
        .bar-row { margin-bottom: 0.7rem; }
        .bar-row:last-child { margin-bottom: 0; }
        .bar-head {
          display: flex;
          justify-content: space-between;
          font-size: 0.83rem;
          font-weight: 500;
          margin-bottom: 0.25rem;
        }
        .bar-mono { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--muted); }
        .bar-track {
          height: 8px;
          background: var(--subtle);
          border-radius: 999px;
          overflow: hidden;
        }
        .bar-fill { height: 100%; border-radius: 999px; }

        /* Editorial HTML Table */
        .ed-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.86rem;
        }
        .ed-table th {
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.69rem;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--muted);
          text-align: left;
          padding: 0.6rem 0.65rem;
          border-bottom: 2px solid var(--ink);
        }
        .ed-table td {
          padding: 0.62rem 0.65rem;
          border-bottom: 1px solid var(--border);
          color: var(--ink);
        }
        .ed-table tr:last-child td { border-bottom: none; }
        .ed-num { text-align: right !important; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }
        .ed-pill {
          display: inline-block;
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.65rem;
          padding: 0.14rem 0.48rem;
          border-radius: 999px;
          background: var(--subtle);
          color: var(--ink);
          margin-left: 0.4rem;
        }
        .ed-pill.win { background: #dcfce7; color: #166534; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_prob_card(probs: np.ndarray):
    rows = []
    for label, p in zip(SHORT_LABELS, probs):
        pct = float(p) * 100
        color = LABEL_HEX[label]
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span>{label}</span><span class="bar-mono">{pct:.1f}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="bento-card"><div class="card-kicker">Class Probability Spectrum</div>{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )


def render_ngram_card(title: str, contribs: list[tuple[str, float]]):
    if not contribs:
        st.markdown('<div class="bento-card"><div class="card-kicker">Token Attribution</div><p style="color:#64615b;margin:0;">No vocabulary n-grams matched in this snippet.</p></div>', unsafe_allow_html=True)
        return
    max_abs = max(abs(w) for _, w in contribs) or 1.0
    rows = []
    for gram, weight in contribs:
        pct = min(100.0, (abs(weight) / max_abs) * 100.0)
        color = "#15803d" if weight >= 0 else "#b91c1c"
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span style="font-family:JetBrains Mono,monospace;font-size:0.8rem;">{html.escape(gram)}</span><span class="bar-mono">{weight:+.4f}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="bento-card"><div class="card-kicker">{html.escape(title)}</div>{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )


def render_precision_coverage_svg():
    # SVG coordinate frame: x=[0.40..0.90], y=[50..100]
    w, h, pad_l, pad_r, pad_t, pad_b = 520, 235, 44, 18, 18, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sx(tau):
        return pad_l + ((tau - 0.40) / 0.50) * pw

    def sy(prec):
        return pad_t + ((100.0 - prec) / 50.0) * ph

    grid = []
    for yv in [50, 60, 70, 80, 90, 100]:
        yy = sy(yv)
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="#ece7dc" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="#64615b" font-family="JetBrains Mono,monospace">{yv}%</text>')
    for tau, cov, _, _, _ in PRECISION_POINTS:
        xx = sx(tau)
        grid.append(f'<text x="{xx:.1f}" y="{h-14}" text-anchor="middle" font-size="9.5" fill="#64615b" font-family="JetBrains Mono,monospace">{tau:.2f}</text>')
        grid.append(f'<text x="{xx:.1f}" y="{h-3}" text-anchor="middle" font-size="8" fill="#949088" font-family="JetBrains Mono,monospace">{cov:.0f}% cov</text>')

    series = [
        ("TF-IDF + LogReg", 2, "#18181b"),
        ("Hybrid Cascade", 3, "#c2410c"),
        ("FinBERT Zero-Shot", 4, "#0f766e"),
    ]
    paths = []
    for name, idx, color in series:
        pts = " ".join(f"{sx(r[0]):.1f},{sy(r[idx]):.1f}" for r in PRECISION_POINTS)
        paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{pts}"/>')
        for r in PRECISION_POINTS:
            paths.append(f'<circle cx="{sx(r[0]):.1f}" cy="{sy(r[idx]):.1f}" r="3.4" fill="{color}"/>')

    legend = (
        '<div style="display:flex;gap:1rem;font-family:JetBrains Mono,monospace;font-size:0.72rem;margin-bottom:0.4rem;">'
        '<span><span style="display:inline-block;width:10px;height:3px;background:#18181b;vertical-align:middle;margin-right:4px;"></span>TF-IDF + LogReg (71.8% &rarr; 93.5%)</span>'
        '<span><span style="display:inline-block;width:10px;height:3px;background:#c2410c;vertical-align:middle;margin-right:4px;"></span>Hybrid Cascade</span>'
        '<span><span style="display:inline-block;width:10px;height:3px;background:#0f766e;vertical-align:middle;margin-right:4px;"></span>FinBERT Zero-Shot</span>'
        '</div>'
    )
    svg = f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;">{"".join(grid)}{"".join(paths)}</svg>'
    st.markdown(
        f'<div class="bento-card"><div class="card-kicker">Directional Alert Precision vs. Abstention Threshold (tau)</div>{legend}{svg}</div>',
        unsafe_allow_html=True,
    )


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", "", str(text))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Preparing TF-IDF signal model...")
def load_or_train_baseline():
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

    train_df, temp_df = train_test_split(df_all, test_size=0.30, stratify=df_all["label"], random_state=SEED)
    _, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)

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


@st.cache_resource(show_spinner="Loading ProsusAI/FinBERT...")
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
        idx_map[int(idx)] = 0 if "neg" in low else (1 if "pos" in low else 2)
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


st.set_page_config(page_title="TapeSignal — Financial Sentiment NLP", layout="wide", initial_sidebar_state="collapsed")
inject_design_system()

pipe, metrics = load_or_train_baseline()
acc_str = f"{metrics['accuracy']:.2%}" if metrics else "82.63%"
f1_str = f"{metrics['macro_f1']:.4f}" if metrics else "0.7703"
spd_str = f"{metrics['ms_per_1k']:.1f} ms/1k" if metrics else "104.0 ms/1k"

st.markdown(
    f"""
    <div class="topbar">
      <div class="brand-wrap">
        <span class="brand-name">TapeSignal</span>
        <span class="brand-sub">Financial Sentiment &amp; Hybrid Routing</span>
      </div>
      <div class="status-pill">
        <span class="status-dot"></span>
        <span>11,778 Headlines &middot; Hybrid Macro-F1 0.7729 &middot; Baseline {acc_str}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

EXAMPLES = [
    "$NVDA beats Q3 revenue estimates and raises full-year data center guidance by 18%",
    "Regional bank shares tumble after reporting higher-than-expected loan loss provisions",
    "Margins narrowed slightly despite stronger-than-expected European sales growth",
    "Company announces date for upcoming Q4 earnings conference call",
]

tab_single, tab_batch, tab_bench = st.tabs([
    "Signal Inspector",
    "Portfolio Screener",
    "Evaluation & Routing",
])

with tab_single:
    left_col, right_col = st.columns([1.1, 1], gap="large")

    with left_col:
        st.markdown('<div class="card-kicker">Headline Input &amp; Routing Policy</div>', unsafe_allow_html=True)
        selected_example = st.selectbox("Sample market headlines", ["(Custom input)"] + EXAMPLES)
        default_text = EXAMPLES[0] if selected_example == "(Custom input)" else selected_example
        headline = st.text_area(
            "Wire headline",
            value=default_text,
            height=92,
            key=f"headline_{selected_example}",
        )
        ctrl_1, ctrl_2 = st.columns([1.4, 1])
        with ctrl_1:
            threshold = st.slider(
                "Abstention threshold (tau)",
                min_value=0.40,
                max_value=0.95,
                value=0.70,
                step=0.05,
            )
        with ctrl_2:
            use_finbert = st.checkbox("Run FinBERT check", value=False)
        st.button("Evaluate Signal", type="primary")

    with right_col:
        cleaned = clean_text(headline)
        if cleaned:
            t0 = time.perf_counter()
            probs = pipe.predict_proba([cleaned])[0]
            lr_ms = (time.perf_counter() - t0) * 1000
            pred_idx = int(np.argmax(probs))
            pred_label = SHORT_LABELS[pred_idx]
            conf = float(probs[pred_idx])
            abstain = conf < threshold

            if abstain:
                bg, border_c, badge_bg, badge_c = "#fffbeb", "#f59e0b", "#fef3c7", "#92400e"
                badge_txt = "ESCALATE TO FINBERT"
                title_txt = f"Uncertain ({conf:.1%} < {threshold:.0%})"
                meta_txt = f"Baseline lean: {pred_label} &middot; Stage-1 latency: {lr_ms:.2f} ms"
            else:
                bg = LABEL_BG[pred_label]
                border_c = LABEL_HEX[pred_label]
                badge_bg = border_c
                badge_c = "#ffffff"
                badge_txt = SIGNAL_MAP[pred_label]
                title_txt = f"{pred_label} ({conf:.1%} confidence)"
                meta_txt = f"Cleared gate (&ge; {threshold:.0%}) &middot; Stage-1 latency: {lr_ms:.2f} ms"

            st.markdown(
                f"""
                <div class="verdict-card" style="background:{bg};border-color:{border_c};margin-top:0;">
                  <span class="verdict-badge" style="background:{badge_bg};color:{badge_c};">{badge_txt}</span>
                  <div class="verdict-title">{title_txt}</div>
                  <div class="verdict-meta">{meta_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_prob_card(probs)
            contribs = explain_tfidf_prediction(pipe, cleaned, pred_idx)
            render_ngram_card(f"Top N-Gram Drivers ({pred_label})", contribs)

            if use_finbert:
                try:
                    fb_probs, fb_ms = predict_finbert_batch([cleaned])
                    fb_p = fb_probs[0]
                    fb_idx = int(np.argmax(fb_p))
                    st.caption(f"FinBERT Benchmark: {SHORT_LABELS[fb_idx]} ({fb_p[fb_idx]:.1%}, {fb_ms:.1f} ms)")
                except ImportError:
                    st.info("Live FinBERT inference requires `torch` and `transformers` (included in `requirements-notebook.txt`).")

with tab_batch:
    uploaded = st.file_uploader("Upload CSV feed (optional)", type=["csv"])
    if uploaded is not None:
        up_df = pd.read_csv(uploaded)
        text_col = st.selectbox("Text column", up_df.columns.tolist())
        batch_texts = up_df[text_col].dropna().astype(str).tolist()[:500]
    else:
        raw_lines = st.text_area("Headlines (one per line)", value="\n".join(EXAMPLES), height=125)
        batch_texts = [line.strip() for line in raw_lines.splitlines() if line.strip()]

    if batch_texts:
        cleaned_list = [clean_text(t) for t in batch_texts]
        probs_mat = pipe.predict_proba(cleaned_list)
        pred_ids = np.argmax(probs_mat, axis=-1)
        confs = probs_mat.max(axis=-1)

        decisions = [SHORT_LABELS[i] if c >= threshold else "ESCALATE" for i, c in zip(pred_ids, confs)]
        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-tile"><div class="kpi-label">Screened</div><div class="kpi-val">{len(batch_texts)}</div><div class="kpi-sub">Batch feed</div></div>
              <div class="kpi-tile"><div class="kpi-label">Bullish</div><div class="kpi-val" style="color:#15803d;">{decisions.count('Bullish')}</div><div class="kpi-sub">Buy / Positive</div></div>
              <div class="kpi-tile"><div class="kpi-label">Bearish</div><div class="kpi-val" style="color:#b91c1c;">{decisions.count('Bearish')}</div><div class="kpi-sub">Sell / Risk</div></div>
              <div class="kpi-tile"><div class="kpi-label">Escalated</div><div class="kpi-val" style="color:#b45309;">{decisions.count('ESCALATE')}</div><div class="kpi-sub">Confidence &lt; {threshold:.0%}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        out_df = pd.DataFrame({
            "Headline": batch_texts,
            "Raw_Sentiment": [SHORT_LABELS[i] for i in pred_ids],
            "Confidence": np.round(confs, 4),
            "Routed_Decision": decisions,
            "Signal": [SIGNAL_MAP[SHORT_LABELS[i]] if d != "ESCALATE" else "REVIEW" for i, d in zip(pred_ids, decisions)],
        })
        st.dataframe(out_df, width="stretch", hide_index=True)
        st.download_button(
            "Export CSV Signals",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="financial_sentiment_signals.csv",
            mime="text/csv",
        )

with tab_bench:
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-tile"><div class="kpi-label">Best Macro-F1</div><div class="kpi-val">0.7729</div><div class="kpi-sub">Hybrid Cascade (tau=0.72)</div></div>
          <div class="kpi-tile"><div class="kpi-label">Contrast Gain</div><div class="kpi-val">+0.0622</div><div class="kpi-sub">0.6756 &rarr; 0.7378 F1</div></div>
          <div class="kpi-tile"><div class="kpi-label">Precision @ 0.80</div><div class="kpi-val">92.1%</div><div class="kpi-sub">53.7% headline coverage</div></div>
          <div class="kpi-tile"><div class="kpi-label">Baseline Speed</div><div class="kpi-val">{spd_str}</div><div class="kpi-sub">249x faster than FinBERT</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_rows = "".join(
        f"<tr><td><strong>{r['model']}</strong><span class='ed-pill {'win' if 'Top' in r['badge'] or 'Best' in r['badge'] else ''}'>{r['badge']}</span></td>"
        f"<td class='ed-num'>{r['acc']}</td><td class='ed-num'><strong>{r['f1']}</strong></td>"
        f"<td class='ed-num'>{r['wf1']}</td><td class='ed-num'>{r['loss']}</td><td class='ed-num'>{r['lat']}</td></tr>"
        for r in BENCHMARK_MODELS
    )
    st.markdown(
        f"""
        <div class="bento-card">
          <div class="card-kicker">Held-Out Test Benchmark (n = 1,767 Deduplicated Headlines &middot; 5-Fold CV: 0.7261 +/- 0.0122)</div>
          <table class="ed-table">
            <thead><tr><th>Model</th><th class="ed-num">Accuracy</th><th class="ed-num">Macro-F1</th><th class="ed-num">Weighted-F1</th><th class="ed-num">Log Loss</th><th class="ed-num">CPU Latency / 1k</th></tr></thead>
            <tbody>{model_rows}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_b1, col_b2 = st.columns([1.05, 1], gap="medium")
    with col_b1:
        render_precision_coverage_svg()
    with col_b2:
        slice_rows = "".join(
            f"<tr><td>{r['slice']}</td>"
            f"<td class='ed-num'>{'<strong>'+r['lr']+'</strong>' if r['best']=='lr' else r['lr']}</td>"
            f"<td class='ed-num'>{r['lgbm']}</td>"
            f"<td class='ed-num'>{r['fb']}</td>"
            f"<td class='ed-num'>{'<strong>'+r['hyb']+'</strong>' if r['best']=='hyb' else r['hyb']}</td></tr>"
            for r in BENCHMARK_SLICES
        )
        st.markdown(
            f"""
            <div class="bento-card">
              <div class="card-kicker">Hard-Case Slice Macro-F1</div>
              <table class="ed-table">
                <thead><tr><th>Slice</th><th class="ed-num">LogReg</th><th class="ed-num">LightGBM</th><th class="ed-num">FinBERT</th><th class="ed-num">Hybrid</th></tr></thead>
                <tbody>{slice_rows}</tbody>
              </table>
            </div>
            """,
            unsafe_allow_html=True,
        )
