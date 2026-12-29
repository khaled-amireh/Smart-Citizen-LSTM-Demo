"""Smart Citizen: a Streamlit interface for the trained complaint LSTM."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.predictor import CLASSES_PATH, load_artifacts, predict_complaint
from src.preprocessing import clean_text


st.set_page_config(
    page_title="Smart Citizen | Complaint Classifier",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "complaint_lstm.keras"
CATEGORY_COPY = {
    "Road Damage": ("◈", "Potholes, cracked pavement, and damaged roads"),
    "Streetlight Fault": ("☼", "Broken, flickering, or unlit streetlights"),
    "Water Leakage": ("◉", "Leaking pipes, taps, and water infrastructure"),
    "Drainage Blockage": ("≋", "Blocked drains, sewers, and street flooding"),
    "Garbage": ("♲", "Missed collection, overflowing bins, and dumping"),
}


@st.cache_resource
def cached_artifacts():
    return load_artifacts()


def clear_complaint():
    st.session_state["complaint_input"] = ""
    st.session_state.pop("prediction", None)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --navy:#13233f; --blue:#3568e8; --muted:#68758b; --line:#e7ebf2; --pale:#f5f8ff; }
    html { scroll-behavior:smooth; }
    .stApp { background:#fff; color:var(--navy); font-family:'DM Sans',sans-serif; }
    .block-container { max-width:1160px; padding-top:1.2rem; padding-bottom:4rem; }
    h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif !important; color:var(--navy) !important; letter-spacing:-.035em; }
    .topbar { display:flex; align-items:center; justify-content:space-between; padding:.55rem 0 1.25rem; border-bottom:1px solid var(--line); margin-bottom:2.5rem; }
    .brand { display:flex; gap:.65rem; align-items:center; font:800 1.06rem Manrope,sans-serif; color:var(--navy); }
    .brand-mark { display:grid; place-items:center; height:36px; width:36px; border-radius:12px; background:#eaf0ff; color:var(--blue); font-size:19px; }
    .navlinks { display:flex; gap:1.65rem; font-size:.9rem; color:#59667a; }
    .navlinks a { color:inherit; text-decoration:none; }
    .hero { padding:1.5rem 0 2.2rem; }
    .eyebrow { color:var(--blue); text-transform:uppercase; letter-spacing:.12em; font-size:.73rem; font-weight:700; margin-bottom:.8rem; }
    .hero h1 { font-size:clamp(2.5rem,6vw,4.4rem); line-height:1.04; margin:0 0 1rem; }
    .hero p { color:var(--muted); max-width:650px; font-size:1.1rem; line-height:1.7; }
    .panel { background:#fff; border:1px solid var(--line); border-radius:20px; padding:1.4rem 1.5rem; box-shadow:0 12px 38px rgba(24,45,83,.055); }
    .section-title { margin:2.8rem 0 1rem; }
    .section-kicker { color:var(--muted); margin-top:-.4rem; margin-bottom:1.25rem; }
    .result-card { background:linear-gradient(130deg,#f1f5ff,#fff 70%); border:1px solid #dce6ff; border-radius:20px; padding:1.55rem; margin:1.1rem 0 1.5rem; }
    .result-label { font-size:.77rem; letter-spacing:.1em; text-transform:uppercase; color:var(--blue); font-weight:700; }
    .result-category { font:800 clamp(1.6rem,4vw,2.2rem) Manrope,sans-serif; color:var(--navy); margin:.38rem 0; }
    .confidence { color:#4d5c72; font-size:.95rem; }
    .category-card { min-height:130px; border:1px solid var(--line); border-radius:16px; padding:1rem; background:#fff; }
    .category-icon { font-size:1.35rem; color:var(--blue); margin-bottom:.45rem; }
    .category-name { font-weight:700; color:var(--navy); margin-bottom:.35rem; }
    .category-desc { color:var(--muted); font-size:.83rem; line-height:1.45; }
    .about-card { background:var(--pale); border-radius:18px; padding:1.45rem; height:100%; }
    div[data-testid="stTextArea"] textarea { border-radius:14px; border-color:#dce2ec; font-size:1rem; min-height:150px; }
    div.stButton > button { border-radius:11px; min-height:44px; font-weight:700; }
    div.stButton > button[kind="primary"] { background:var(--blue); border-color:var(--blue); }
    .footer { border-top:1px solid var(--line); margin-top:3rem; padding-top:1.1rem; color:var(--muted); font-size:.82rem; }
    @media(max-width:700px) { .navlinks { gap:.75rem; font-size:.77rem; } .panel { padding:1.1rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="topbar"><div class="brand"><span class="brand-mark">⌂</span>Smart Citizen</div>'
    '<nav class="navlinks"><a href="#home">Home</a><a href="#about">About</a>'
    '<a href="#model-information">Model Information</a></nav></div>',
    unsafe_allow_html=True,
)

st.markdown('<div id="home"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="eyebrow">A clearer path to civic care</div>'
    '<h1>Your Voice,<br>Smarter City.</h1>'
    '<p>An AI-powered solution that automatically classifies municipal complaints into meaningful categories.</p></div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.subheader("Describe your complaint")
    st.markdown("Share a few details and the LSTM will suggest the closest category.")
    complaint = st.text_area(
        "Municipal complaint",
        placeholder="Describe your municipal complaint here...",
        label_visibility="collapsed",
        key="complaint_input",
        max_chars=5000,
    )
    analyze_col, clear_col, _ = st.columns([1.7, 1, 4])
    with analyze_col:
        analyze = st.button("Analyze Complaint", type="primary", use_container_width=True)
    with clear_col:
        st.button("Clear", use_container_width=True, on_click=clear_complaint)

if analyze:
    if not complaint.strip():
        st.error("Enter a complaint before analyzing.")
    else:
        if len(clean_text(complaint).split()) < 2:
            st.error("Please enter at least two words describing the complaint.")
        elif not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
            st.error("The trained model artifact is unavailable. Check the repository's `models/` files.")
        else:
            try:
                with st.spinner("Analyzing your complaint…"):
                    model, class_names = cached_artifacts()
                    st.session_state["prediction"] = predict_complaint(model, class_names, complaint)
            except Exception as error:
                st.error(f"Could not analyze this complaint: {error}")

if st.session_state.get("prediction"):
    result = st.session_state["prediction"]
    st.markdown(
        f'<div class="result-card"><div class="result-label">LSTM prediction</div>'
        f'<div class="result-category">{result["category"]}</div>'
        f'<div class="confidence">Confidence · <b>{result["confidence"]:.1%}</b></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Probability by category")
    probabilities = result["probabilities"]
    for name, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        st.markdown(f"**{name}** · {probability:.1%}")
        st.progress(probability)
    st.caption("Predictions are suggestions and should be reviewed by a person.")

st.markdown('<div class="section-title"><h2>Supported categories</h2></div>', unsafe_allow_html=True)
cards = st.columns(5)
for column, (name, (icon, description)) in zip(cards, CATEGORY_COPY.items()):
    with column:
        st.markdown(
            f'<div class="category-card"><div class="category-icon">{icon}</div>'
            f'<div class="category-name">{name}</div><div class="category-desc">{description}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div id="about" class="section-title"><h2>About the project</h2></div>', unsafe_allow_html=True)
about_left, about_right = st.columns(2)
with about_left:
    st.markdown(
        '<div class="about-card"><h3>Built to understand civic needs</h3>'
        '<p>Smart Citizen uses a Long Short-Term Memory (LSTM) neural network to classify written complaints. '
        'It was trained on 5,195 original complaint records and predicts one of five municipal categories.</p></div>',
        unsafe_allow_html=True,
    )
with about_right:
    st.markdown(
        '<div class="about-card"><h3>A helpful first suggestion</h3>'
        '<p>The result is a category suggestion for human review. This demo does not submit complaints to a municipality, '
        'and its predictions should not replace local assessment.</p></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div id="model-information" class="section-title"><h2>Model information</h2></div>', unsafe_allow_html=True)
if MODEL_PATH.is_file() and (ROOT / "models" / "training_metadata.json").is_file():
    metadata = json.loads((ROOT / "models" / "training_metadata.json").read_text(encoding="utf-8"))
    metric_cols = st.columns(4)
    metric_cols[0].metric("Architecture", "LSTM")
    metric_cols[1].metric("Embedding / units", "64 / 64")
    metric_cols[2].metric("Test accuracy", f'{metadata["test_accuracy"]:.2%}')
    metric_cols[3].metric("Macro F1", f'{metadata["test_macro_f1"]:.2%}')
    st.caption("TextVectorization → Embedding(64) → LSTM(64) → Dropout(0.3) → Dense(5, softmax) · Adam · sparse categorical crossentropy")
else:
    st.info("Train the LSTM once with `python train_model.py` to view model evaluation details.")

st.markdown('<div class="footer">Smart Citizen · AI-Powered Municipal Complaint Classification</div>', unsafe_allow_html=True)
