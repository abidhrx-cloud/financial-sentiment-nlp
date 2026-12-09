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
SIGNAL_MAP = {"Bearish": "SHORT / RISK ALERT", "Bullish": "LONG / POSITIVE", "Neutral": "NEUTRAL / HOLD"}
LABEL_HEX = {"Bearish": "#ef4444", "Bullish": "#10b981", "Neutral": "#94a3b8"}
ARTIFACT_PATH = "artifacts/tfidf_logreg_sentiment.joblib"

BENCHMARK_MODELS = [
    {"model": "Hybrid Cascade (tau=0.72)", "tag": "TOP F1", "acc": "81.61%", "f1": "0.7729", "wf1": "0.8189", "loss": "0.5301", "lat": "9,265.5 ms"},
    {"model": "TF-IDF + LogReg (C=5.0)", "tag": "FASTEST", "acc": "82.63%", "f1": "0.7703", "wf1": "0.8267", "loss": "0.4988", "lat": "104.0 ms"},
    {"model": "TF-IDF + LightGBM", "tag": "TREE", "acc": "75.95%", "f1": "0.6810", "wf1": "0.7633", "loss": "0.6337", "lat": "46.8 ms"},
    {"model": "ProsusAI/FinBERT (Zero-Shot)", "tag": "SHIFT", "acc": "71.36%", "f1": "0.6709", "wf1": "0.7226", "loss": "0.7243", "lat": "25,859.9 ms"},
]

BENCHMARK_SLICES = [
    {"slice": "All Test (n=1,767)", "lr": "0.7703", "lgbm": "0.6810", "fb": "0.6709", "hyb": "0.7729"},
    {"slice": "Numerical / Earnings (n=837)", "lr": "0.8182", "lgbm": "0.7376", "fb": "0.7108", "hyb": "0.8074"},
    {"slice": "Contrast / Negation (n=76)", "lr": "0.6756", "lgbm": "0.6465", "fb": "0.6010", "hyb": "0.7378"},
    {"slice": "Short <= 8 Words (n=437)", "lr": "0.8282", "lgbm": "0.7437", "fb": "0.6921", "hyb": "0.8165"},
]

PRECISION_POINTS = [
    (0.40, 99.0, 71.8, 69.6, 54.7),
    (0.50, 90.7, 75.3, 70.2, 55.1),
    (0.60, 79.2, 80.6, 71.9, 57.1),
    (0.70, 67.2, 86.5, 74.3, 60.3),
    (0.80, 53.7, 92.1, 79.7, 66.0),
    (0.90, 33.5, 93.5, 83.0, 75.1),
]


def inject_quant_terminal_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
          --bg: #0b0f14;
          --panel: #121821;
          --panel-2: #17202c;
          --border: #243042;
          --text: #e6edf3;
          --muted: #8b9bb0;
          --amber: #f59e0b;
          --green: #10b981;
          --red: #ef4444;
          --cyan: #38bdf8;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
          color-scheme: dark !important;
          background-color: var(--bg) !important;
          color: var(--text) !important;
          font-family: 'Space Grotesk', -apple-system, sans-serif;
        }
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
        .stRadio label, .stRadio span, .stCheckbox label, .stCheckbox span,
        .stMarkdown p, .stMarkdown li, [data-testid="stSlider"] div,
        [data-baseweb="select"] span, [data-baseweb="select"] div,
        [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stThumbValue"] {
          color: var(--text) !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
          background-color: var(--panel) !important;
          color: var(--text) !important;
          border: 1px solid var(--border) !important;
        }
        ul[role="listbox"] li { color: var(--text) !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer, [data-testid="collapsedControl"] {
          display: none !important;
        }

        .block-container { max-width: 1240px; padding-top: 1.25rem !important; padding-bottom: 2.5rem !important; }

        .ticker-bar {
          display: flex; justify-content: space-between; align-items: center;
          background: #070a0e; border: 1px solid var(--border);
          padding: 0.45rem 0.9rem; margin-bottom: 0.9rem;
          font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
          color: var(--muted); flex-wrap: wrap; gap: 0.6rem;
        }
        .tk-item strong { color: var(--amber); margin-right: 0.3rem; }
        .tk-up { color: var(--green); }
        .tk-dn { color: var(--red); }

        .term-header {
          display: flex; justify-content: space-between; align-items: flex-end;
          border-bottom: 1px solid var(--border); padding-bottom: 0.75rem; margin-bottom: 1rem;
        }
        .term-title {
          font-family: 'Space Grotesk', sans-serif; font-size: 1.55rem; font-weight: 700;
          color: #ffffff; letter-spacing: -0.02em; margin: 0;
        }
        .term-title span { color: var(--amber); }
        .term-sub {
          font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--muted);
          text-transform: uppercase; letter-spacing: 0.12em;
        }

        /* Terminal Tabs */
        [data-baseweb="tab-list"] {
          background: transparent !important;
          border-bottom: 1px solid var(--border);
          gap: 1.2rem; margin-bottom: 1.1rem;
        }
        [data-baseweb="tab"] {
          background: transparent !important;
          padding: 0.45rem 0.2rem !important;
          font-family: 'JetBrains Mono', monospace !important;
          font-size: 0.78rem !important;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--muted) !important;
          border-bottom: 2px solid transparent !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
          color: var(--amber) !important;
          border-bottom: 2px solid var(--amber) !important;
        }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

        .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div {
          background-color: var(--panel) !important;
          border: 1px solid var(--border) !important;
          border-radius: 4px !important;
          color: var(--text) !important;
          font-family: 'JetBrains Mono', monospace !important;
          font-size: 0.84rem !important;
        }
        .stButton > button[kind="primary"] {
          background: var(--amber) !important; color: #090d12 !important;
          border: none !important; border-radius: 4px !important;
          font-family: 'JetBrains Mono', monospace !important;
          font-weight: 700 !important; font-size: 0.78rem !important;
          text-transform: uppercase; letter-spacing: 0.08em;
        }
        [data-testid="stDownloadButton"] button {
          background: var(--panel) !important; color: var(--amber) !important;
          border: 1px solid var(--amber) !important; border-radius: 4px !important;
          font-family: 'JetBrains Mono', monospace !important;
        }

        .term-box {
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 4px;
          padding: 0.95rem 1.1rem;
          margin-bottom: 0.9rem;
        }
        .term-kicker {
          font-family: 'JetBrains Mono', monospace; font-size: 0.68rem;
          text-transform: uppercase; letter-spacing: 0.14em; color: var(--muted);
          margin-bottom: 0.6rem;
        }
        .signal-banner {
          background: var(--panel-2);
          border: 1px solid var(--border);
          border-left: 4px solid var(--amber);
          border-radius: 4px;
          padding: 0.9rem 1.1rem;
          margin-bottom: 0.9rem;
          display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem;
        }
        .sig-main { font-size: 1.35rem; font-weight: 700; color: #ffffff; }
        .sig-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: var(--muted); margin-top: 0.2rem; }
        .sig-pill {
          font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700;
          padding: 0.3rem 0.7rem; border-radius: 3px; letter-spacing: 0.1em;
        }

        .bar-row { margin-bottom: 0.62rem; }
        .bar-head {
          display: flex; justify-content: space-between;
          font-family: 'JetBrains Mono', monospace; font-size: 0.77rem; margin-bottom: 0.2rem;
        }
        .bar-track { height: 7px; background: #1e293b; border-radius: 2px; overflow: hidden; }
        .bar-fill { height: 100%; }

        .term-table { width: 100%; border-collapse: collapse; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }
        .term-table th {
          color: var(--muted); text-align: left; padding: 0.5rem 0.55rem;
          border-bottom: 1px solid var(--border); font-size: 0.68rem; text-transform: uppercase;
        }
        .term-table td { padding: 0.52rem 0.55rem; border-bottom: 1px solid #1a2330; color: var(--text); }
        .term-num { text-align: right !important; }
        .tag-sm {
          font-size: 0.62rem; padding: 0.1rem 0.4rem; border-radius: 2px;
          background: rgba(245,158,11,0.16); color: var(--amber); margin-left: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_prob_bars(probs: np.ndarray):
    rows = []
    for label, p in zip(SHORT_LABELS, probs):
        pct = float(p) * 100
        col = LABEL_HEX[label]
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span>{label.upper()}</span><span style="color:{col};">{pct:.1f}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{col};"></div></div>'
            f'</div>'
        )
    st.markdown(f'<div class="term-box"><div class="term-kicker">Softmax Class Probabilities</div>{"".join(rows)}</div>', unsafe_allow_html=True)


def render_ngram_bars(title: str, contribs: list[tuple[str, float]]):
    if not contribs:
        st.markdown('<div class="term-box"><div class="term-kicker">Token Attribution</div><p style="color:#8b9bb0;margin:0;font-size:0.82rem;">No vocabulary n-grams matched.</p></div>', unsafe_allow_html=True)
        return
    max_abs = max(abs(w) for _, w in contribs) or 1.0
    rows = []
    for gram, w in contribs:
        pct = min(100.0, (abs(w) / max_abs) * 100.0)
        col = "#10b981" if w >= 0 else "#ef4444"
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span>{html.escape(gram)}</span><span style="color:{col};">{w:+.4f}</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{col};"></div></div>'
            f'</div>'
        )
    st.markdown(f'<div class="term-box"><div class="term-kicker">{html.escape(title)}</div>{"".join(rows)}</div>', unsafe_allow_html=True)


def render_precision_coverage_svg():
    w, h, pad_l, pad_r, pad_t, pad_b = 520, 225, 42, 16, 16, 32
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    sx = lambda tau: pad_l + ((tau - 0.40) / 0.50) * pw
    sy = lambda prec: pad_t + ((100.0 - prec) / 50.0) * ph

    grid = []
    for yv in [50, 60, 70, 80, 90, 100]:
        yy = sy(yv)
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="#1f2937" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l-7}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#8b9bb0" font-family="JetBrains Mono,monospace">{yv}%</text>')
    for tau, cov, _, _, _ in PRECISION_POINTS:
        xx = sx(tau)
        grid.append(f'<text x="{xx:.1f}" y="{h-14}" text-anchor="middle" font-size="9" fill="#8b9bb0" font-family="JetBrains Mono,monospace">{tau:.2f}</text>')
        grid.append(f'<text x="{xx:.1f}" y="{h-3}" text-anchor="middle" font-size="7.5" fill="#64748b" font-family="JetBrains Mono,monospace">{cov:.0f}%cov</text>')

    paths = []
    for idx, col in [(2, "#f59e0b"), (3, "#10b981"), (4, "#38bdf8")]:
        pts = " ".join(f"{sx(r[0]):.1f},{sy(r[idx]):.1f}" for r in PRECISION_POINTS)
        paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3" points="{pts}"/>')
        for r in PRECISION_POINTS:
            paths.append(f'<circle cx="{sx(r[0]):.1f}" cy="{sy(r[idx]):.1f}" r="3.2" fill="{col}"/>')

    legend = (
        '<div style="display:flex;gap:1rem;font-family:JetBrains Mono,monospace;font-size:0.7rem;margin-bottom:0.4rem;color:#cbd5e1;">'
        '<span><span style="color:#f59e0b;">&#9632;</span> LogReg (71.8%&rarr;93.5%)</span>'
        '<span><span style="color:#10b981;">&#9632;</span> Hybrid Cascade</span>'
        '<span><span style="color:#38bdf8;">&#9632;</span> FinBERT Zero-Shot</span>'
        '</div>'
    )
    svg = f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;">{"".join(grid)}{"".join(paths)}</svg>'
    st.markdown(f'<div class="term-box"><div class="term-kicker">Precision-Coverage Abstention Curve</div>{legend}{svg}</div>', unsafe_allow_html=True)


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", "", str(text))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Initializing TF-IDF terminal engine...")
def load_or_train_baseline():
    if os.path.exists(ARTIFACT_PATH):
        return joblib.load(ARTIFACT_PATH), None
    raw_ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    df_all = pd.concat([raw_ds["train"].to_pandas(), raw_ds["validation"].to_pandas()], ignore_index=True)
    df_all["clean_text"] = df_all["text"].apply(clean_text)
    df_all = df_all[df_all["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    train_df, temp_df = train_test_split(df_all, test_size=0.30, stratify=df_all["label"], random_state=SEED)
    _, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, min_df=2)),
        ("clf", LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])
    pipe.fit(train_df["clean_text"], train_df["label"])
    return pipe, {"accuracy": accuracy_score(test_df["label"], pipe.predict(test_df["clean_text"]))}


@st.cache_resource(show_spinner="Loading ProsusAI/FinBERT...")
def load_finbert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()
    idx_map = {int(i): (0 if "neg" in l.lower() else (1 if "pos" in l.lower() else 2)) for i, l in model.config.id2label.items()}
    return tokenizer, model, idx_map, torch


def predict_finbert_batch(texts):
    tokenizer, model, idx_map, torch = load_finbert()
    t0 = time.perf_counter()
    with torch.no_grad():
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt")
        raw_probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
    aligned = np.zeros_like(raw_probs)
    for r_i, d_i in idx_map.items():
        aligned[:, d_i] = raw_probs[:, r_i]
    return aligned, (time.perf_counter() - t0) * 1000


def explain_tfidf_prediction(pipe: Pipeline, text: str, class_idx: int, top_k: int = 8):
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    x_vec = vec.transform([text])
    fnames = vec.get_feature_names_out()
    weights = clf.coef_[class_idx]
    contribs = [(fnames[c], round(float(x_vec[0, c] * weights[c]), 4)) for c in x_vec.nonzero()[1]]
    contribs.sort(key=lambda item: abs(item[1]), reverse=True)
    return contribs[:top_k]


st.set_page_config(page_title="TAPESIGNAL // Quant NLP Terminal", layout="wide", initial_sidebar_state="collapsed")
inject_quant_terminal_styles()
pipe, _ = load_or_train_baseline()

st.markdown(
    """
    <div class="ticker-bar">
      <span class="tk-item"><strong>DATASET</strong>11,778 UNIQUE HEADLINES</span>
      <span class="tk-item"><strong>HYBRID F1</strong><span class="tk-up">0.7729</span></span>
      <span class="tk-item"><strong>CONTRAST SLICE</strong><span class="tk-up">+0.0622</span></span>
      <span class="tk-item"><strong>PRECISION @ 0.80</strong><span class="tk-up">92.1%</span></span>
      <span class="tk-item"><strong>STAGE-1 LATENCY</strong>0.10 ms/msg</span>
    </div>
    <div class="term-header">
      <div>
        <h1 class="term-title">TAPE<span>SIGNAL</span> // NLP ROUTER</h1>
        <div class="term-sub">TF-IDF + LogReg (C=5.0) &rarr; Confidence Gate &rarr; ProsusAI/FinBERT Escalation</div>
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

tab_live, tab_batch, tab_bench = st.tabs(["01_LIVE_ROUTER", "02_BATCH_SCREENER", "03_BENCHMARKS_CURVES"])

with tab_live:
    rail, desk = st.columns([0.95, 1.55], gap="large")
    with rail:
        st.markdown('<div class="term-kicker">Wire Feed &amp; Gate Parameters</div>', unsafe_allow_html=True)
        selected_ex = st.selectbox("Feed preset", ["(Custom wire)"] + EXAMPLES)
        default_txt = EXAMPLES[0] if selected_ex == "(Custom wire)" else selected_ex
        headline = st.text_area("Headline text", value=default_txt, height=105, key=f"hl_{selected_ex}")
        threshold = st.slider("Escalation gate (tau)", 0.40, 0.95, 0.70, 0.05)
        use_finbert = st.checkbox("Run FinBERT escalation check", value=False)
        st.button("Execute Signal", type="primary")

    with desk:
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
                border_c, pill_bg, pill_c = "#f59e0b", "rgba(245,158,11,0.18)", "#f59e0b"
                sig_text = f"ESCALATE -> FINBERT ({conf:.1%} < {threshold:.0%})"
                pill_text = "UNCERTAIN"
            else:
                border_c = LABEL_HEX[pred_label]
                pill_bg = f"{border_c}28"
                pill_c = border_c
                sig_text = f"{pred_label.upper()} ({conf:.1%})"
                pill_text = SIGNAL_MAP[pred_label]

            st.markdown(
                f"""
                <div class="signal-banner" style="border-left-color:{border_c};">
                  <div>
                    <div class="sig-main">{sig_text}</div>
                    <div class="sig-meta">STAGE-1 TF-IDF + LOGREG &middot; LATENCY {lr_ms:.2f} MS &middot; LEAN: {pred_label.upper()}</div>
                  </div>
                  <div class="sig-pill" style="background:{pill_bg};color:{pill_c};border:1px solid {border_c};">{pill_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_p, c_n = st.columns([1, 1.15], gap="medium")
            with c_p:
                render_prob_bars(probs)
            with c_n:
                render_ngram_bars(f"N-Gram Weights ({pred_label})", explain_tfidf_prediction(pipe, cleaned, pred_idx))

            render_precision_coverage_svg()

            if use_finbert:
                try:
                    fb_probs, fb_ms = predict_finbert_batch([cleaned])
                    fb_p = fb_probs[0]
                    fb_idx = int(np.argmax(fb_p))
                    st.caption(f"FinBERT Output: {SHORT_LABELS[fb_idx].upper()} ({fb_p[fb_idx]:.1%}, {fb_ms:.1f} ms)")
                except ImportError:
                    st.info("Live FinBERT requires `torch` + `transformers` (`requirements-notebook.txt`).")

with tab_batch:
    uploaded = st.file_uploader("Upload CSV wire log", type=["csv"])
    if uploaded is not None:
        up_df = pd.read_csv(uploaded)
        col = st.selectbox("Text column", up_df.columns.tolist())
        batch_texts = up_df[col].dropna().astype(str).tolist()[:500]
    else:
        raw_lines = st.text_area("Batch headlines (1 per line)", value="\n".join(EXAMPLES), height=130)
        batch_texts = [l.strip() for l in raw_lines.splitlines() if l.strip()]

    if batch_texts:
        probs_mat = pipe.predict_proba([clean_text(t) for t in batch_texts])
        pred_ids = np.argmax(probs_mat, axis=-1)
        confs = probs_mat.max(axis=-1)
        decisions = [SHORT_LABELS[i] if c >= threshold else "ESCALATE" for i, c in zip(pred_ids, confs)]
        out_df = pd.DataFrame({
            "Headline": batch_texts,
            "Sentiment": [SHORT_LABELS[i] for i in pred_ids],
            "Confidence": np.round(confs, 4),
            "Routed_Action": decisions,
        })
        st.dataframe(out_df, width="stretch", hide_index=True)
        st.download_button("Export Screened CSV", data=out_df.to_csv(index=False).encode("utf-8"), file_name="tapesignal_batch.csv", mime="text/csv")

with tab_bench:
    m_rows = "".join(
        f"<tr><td>{r['model']}<span class='tag-sm'>{r['tag']}</span></td>"
        f"<td class='term-num'>{r['acc']}</td><td class='term-num' style='color:#f59e0b;font-weight:700;'>{r['f1']}</td>"
        f"<td class='term-num'>{r['wf1']}</td><td class='term-num'>{r['loss']}</td><td class='term-num'>{r['lat']}</td></tr>"
        for r in BENCHMARK_MODELS
    )
    st.markdown(
        f"""
        <div class="term-box">
          <div class="term-kicker">Held-Out Test Benchmark (n=1,767 &middot; 5-Fold CV: 0.7261 +/- 0.0122)</div>
          <table class="term-table">
            <thead><tr><th>Model</th><th class="term-num">Acc</th><th class="term-num">Macro-F1</th><th class="term-num">Weighted-F1</th><th class="term-num">Log Loss</th><th class="term-num">Latency/1k</th></tr></thead>
            <tbody>{m_rows}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s_rows = "".join(
        f"<tr><td>{r['slice']}</td><td class='term-num'>{r['lr']}</td><td class='term-num'>{r['lgbm']}</td><td class='term-num'>{r['fb']}</td><td class='term-num' style='color:#10b981;font-weight:700;'>{r['hyb']}</td></tr>"
        for r in BENCHMARK_SLICES
    )
    st.markdown(
        f"""
        <div class="term-box">
          <div class="term-kicker">Hard-Case Slice Breakdown (Macro-F1)</div>
          <table class="term-table">
            <thead><tr><th>Slice</th><th class="term-num">LogReg</th><th class="term-num">LightGBM</th><th class="term-num">FinBERT</th><th class="term-num">Hybrid (tau=0.72)</th></tr></thead>
            <tbody>{s_rows}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
