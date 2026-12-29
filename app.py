"""Smart Citizen: a polished Streamlit interface for the trained complaint LSTM."""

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
    "Road Damage": ("↗", "Potholes, cracked pavement, and damaged roads", "#d97932"),
    "Streetlight Fault": ("☼", "Broken, flickering, or unlit streetlights", "#aa7b16"),
    "Water Leakage": ("◉", "Leaking pipes and water infrastructure", "#3277cf"),
    "Drainage Blockage": ("≋", "Blocked drains and street flooding", "#558b77"),
    "Garbage": ("▤", "Missed collection, overflowing bins, and dumping", "#7c67af"),
}
EXAMPLES = {
    "Road Damage": "There is a large pothole on the main road near my house.",
    "Streetlight Fault": "The streetlight near my house is broken and does not turn on at night.",
    "Water Leakage": "Water is leaking continuously from a damaged pipe on the street.",
    "Drainage Blockage": "The drainage system is blocked and rainwater is flooding the road.",
    "Garbage": "Garbage bins are overflowing and waste is scattered across the street.",
}


@st.cache_resource
def cached_artifacts():
    return load_artifacts()


def clear_complaint() -> None:
    st.session_state["complaint_input"] = ""
    st.session_state.pop("prediction", None)


def choose_example(text: str) -> None:
    st.session_state["complaint_input"] = text
    st.session_state.pop("prediction", None)


def update_complaint() -> None:
    st.session_state.pop("prediction", None)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { color-scheme:light; --navy:#14243b; --blue:#2864d7; --muted:#65748a; --line:#e3e9f1; --pale:#f5f8fc; }
    html { scroll-behavior:smooth; }
    .stApp { background:#fff !important; color:var(--navy); font-family:'DM Sans',sans-serif; color-scheme:light; }
    header[data-testid="stHeader"] { height:3.25rem; background:#fff !important; z-index:1000; }
    div[data-testid="stToolbar"] { background:#fff !important; }
    .block-container { max-width:1160px; padding:4.25rem 1.5rem 3rem; }
    h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif !important; color:var(--navy) !important; letter-spacing:-.035em; }
    .topbar { display:flex; align-items:center; justify-content:space-between; gap:1.5rem; padding:.35rem 0 .8rem; border-bottom:1px solid var(--line); margin-bottom:1.45rem; }
    .brand { display:flex; gap:.65rem; align-items:center; white-space:nowrap; font:800 1.04rem Manrope,sans-serif; color:var(--navy); }
    .brand-mark { display:grid; place-items:center; height:36px; width:36px; border-radius:11px; background:#eaf1ff; color:var(--blue); font-size:19px; }
    .navlinks { display:flex; flex-wrap:wrap; align-items:center; gap:clamp(.8rem,2.3vw,1.7rem); font-size:.88rem; color:#59677b; }
    .navlinks a { color:inherit; text-decoration:none; padding:.45rem .1rem; border-bottom:2px solid transparent; }
    .navlinks a:hover,.navlinks a:focus-visible { color:var(--blue); border-color:var(--blue); }
    .hero { padding:.2rem 0 .7rem; }
    .eyebrow { color:var(--blue); text-transform:uppercase; letter-spacing:.12em; font-size:.73rem; font-weight:700; margin-bottom:.65rem; }
    .hero h1 { font-size:clamp(2.55rem,6vw,4.35rem); line-height:1.04; margin:0 0 .9rem; }
    .hero p { color:var(--muted); max-width:690px; font-size:1.08rem; line-height:1.7; margin:.4rem 0; }
    .hero-note { display:inline-flex; align-items:center; gap:.5rem; margin-top:.75rem; padding:.4rem .65rem; border:1px solid var(--line); border-radius:8px; color:#53627a; background:#fff; font-size:.8rem; }
    .section-title { margin:1.65rem 0 .45rem; }
    .section-kicker { color:var(--muted); margin:.1rem 0 .8rem; line-height:1.6; }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line); border-radius:16px; box-shadow:0 8px 30px rgba(26,48,83,.045); }
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextArea"] textarea[data-baseweb="textarea"] {
      border-radius:10px; border:1px solid #cbd5e1; background:#fff !important; color:#14243b !important;
      -webkit-text-fill-color:#14243b; color-scheme:light; font-size:1rem; line-height:1.55; min-height:148px;
    }
    div[data-testid="stTextArea"] textarea::placeholder { color:#68758a !important; -webkit-text-fill-color:#68758a; opacity:1; }
    div[data-testid="stTextArea"] textarea:focus { border-color:var(--blue); box-shadow:0 0 0 1px var(--blue); }
    div[data-testid="stButton"] > button { border-radius:9px; min-height:42px; font-weight:700; transition:background-color .15s ease,border-color .15s ease; }
    div[data-testid="stButton"] > button[kind="primary"] { background:#2864d7 !important; color:#fff !important; border:1px solid #2864d7 !important; }
    div[data-testid="stButton"] > button[kind="primary"]:hover { background:#1d54bd !important; border-color:#1d54bd !important; }
    div[data-testid="stButton"] > button[kind="secondary"],
    div[data-testid="stButton"] > button:not([kind="primary"]) {
      background:#fff !important; color:#14243b !important; border:1px solid #cbd5e1 !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover,
    div[data-testid="stButton"] > button:not([kind="primary"]):hover { background:#f1f5f9 !important; border-color:#94a3b8 !important; }
    div[data-testid="stButton"] > button:focus-visible { outline:3px solid #85aaff !important; outline-offset:2px; }
    div[data-testid="stButton"] > button:disabled { background:#e7edf6 !important; color:#42536b !important; border-color:#d5deea !important; opacity:1; }
    div[data-testid="stProgress"] [role="progressbar"] {
      background-color:#d6dfeb !important;
      border-radius:999px;
    }
    div[data-testid="stProgress"] [role="progressbar"] > div {
      background-color:#2864d7 !important;
      border-radius:999px;
    }
    .result-card { background:linear-gradient(120deg,#f0f5ff,#fff 75%); border:1px solid #d9e5fb; border-radius:15px; padding:1.3rem 1.45rem; margin:.65rem 0 1rem; }
    .result-label { font-size:.72rem; letter-spacing:.11em; text-transform:uppercase; color:var(--blue); font-weight:700; }
    .result-category { font:800 clamp(1.55rem,4vw,2.1rem) Manrope,sans-serif; color:var(--navy); margin:.25rem 0; }
    .confidence { color:#4d5c72; font-size:.93rem; }
    .result-note { border-left:3px solid #9bb6e9; padding:.6rem .8rem; margin-top:.8rem; color:#52627a; font-size:.84rem; line-height:1.5; background:#f8faff; }
    .category-card { min-height:133px; border:1px solid var(--line); border-radius:12px; padding:1rem; background:#fff; }
    .category-icon { display:grid; place-items:center; width:34px; height:34px; border-radius:10px; background:#f2f5fa; font-size:1.25rem; margin-bottom:.6rem; }
    .category-name { font-weight:700; color:var(--navy); margin-bottom:.35rem; font-size:.9rem; }
    .category-desc { color:var(--muted); font-size:.79rem; line-height:1.45; }
    .example-card { min-height:137px; border:1px solid var(--line); border-radius:11px; padding:.8rem; background:#fff; }
    .example-title { font-weight:700; font-size:.86rem; margin-bottom:.45rem; }
    .example-copy { color:var(--muted); font-size:.79rem; line-height:1.45; }
    .about-card { background:var(--pale); border:1px solid #edf1f6; border-radius:13px; padding:1.2rem; min-height:145px; }
    .step-card { height:100%; background:#fff; border:1px solid var(--line); border-radius:12px; padding:1rem; }
    .step-number { color:var(--blue); font-weight:800; font-size:.75rem; letter-spacing:.08em; }
    .footer { border-top:1px solid var(--line); margin-top:2.8rem; padding:1.25rem 0 .2rem; color:var(--muted); font-size:.82rem; line-height:1.7; }
    .footer a { color:#4e607b; text-decoration:none; }
    @media(max-width:760px) {
      header[data-testid="stHeader"] { height:2.9rem; }
      .block-container { padding:3.8rem 1rem 2.25rem; }
      .topbar { align-items:flex-start; flex-direction:column; gap:.55rem; margin-bottom:1.1rem; }
      .navlinks { gap:.65rem 1rem; font-size:.83rem; }
      .hero { padding:.1rem 0 .4rem; }
      .hero p { font-size:1rem; }
      .category-card,.example-card { min-height:0; }
      div[data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.65rem; }
      div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { flex:1 1 42%; min-width:0; }
    }
    @media(max-width:430px) { .hero h1 { font-size:2.65rem; } .navlinks { gap:.45rem .85rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="topbar"><div class="brand"><span class="brand-mark">SC</span>Smart Citizen</div>'
    '<nav class="navlinks" aria-label="Main navigation"><a href="#home">Home</a>'
    '<a href="#about">About</a><a href="#model-information">Model Information</a></nav></div>',
    unsafe_allow_html=True,
)

st.markdown('<div id="home"></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="eyebrow">Civic technology · Complaint classification</div>'
    '<h1>Your Voice,<br>Smarter City.</h1>'
    '<p>An AI-powered solution that automatically classifies municipal complaints into meaningful categories.</p>'
    '<div class="hero-note">A category suggestion for human review</div></div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="section-title"><h2>Describe Your Complaint</h2></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-kicker">Describe the issue in a sentence or two. The trained LSTM model will suggest the closest category.</div>',
    unsafe_allow_html=True,
)
with st.container(border=True):
    complaint = st.text_area(
        "Municipal complaint",
        placeholder="For example: A large pothole near the school is damaging cars.",
        label_visibility="collapsed",
        key="complaint_input",
        max_chars=5000,
        height=155,
        help="After editing, press Ctrl+Enter or click outside the text box to apply the text and update validation.",
        on_change=update_complaint,
    )
    cleaned_words = len(clean_text(complaint).split())
    analyze_col, clear_col, hint_col = st.columns([1.65, 1, 3.7], vertical_alignment="center")
    with analyze_col:
        analyze = st.button(
            "Analyze Complaint",
            type="primary",
            use_container_width=True,
            disabled=cleaned_words < 2,
        )
    with clear_col:
        st.button("Clear", use_container_width=True, on_click=clear_complaint)
    with hint_col:
        if not complaint:
            st.caption("Enter at least two words, then apply the text with Ctrl+Enter or by leaving the box.")
        elif cleaned_words < 2:
            st.caption("Please enter at least two words to analyze.")
        elif len(complaint) >= 5000:
            st.caption("Maximum length reached (5,000 characters).")

if analyze:
    if not complaint.strip():
        st.error("Enter a complaint before analyzing.")
    elif cleaned_words < 2:
        st.error("Please enter at least two words describing the complaint.")
    elif not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
        st.error("The trained model artifact is unavailable. Check the repository's `models/` files.")
    else:
        try:
            with st.spinner("Analyzing your complaint…"):
                model, class_names = cached_artifacts()
                st.session_state["prediction"] = predict_complaint(model, class_names, complaint)
        except Exception as error:
            st.session_state.pop("prediction", None)
            st.error(f"Could not analyze this complaint: {error}")

if st.session_state.get("prediction"):
    result = st.session_state["prediction"]
    icon = CATEGORY_COPY.get(result["category"], ("•", "", "#2864d7"))[0]
    st.markdown(
        f'<div class="result-card"><div class="result-label">Model suggestion</div>'
        f'<div class="result-category">{icon} &nbsp;{result["category"]}</div>'
        f'<div class="confidence">Model confidence: <b>{result["confidence"]:.1%}</b></div>'
        '<div class="result-note">The model provides an AI-generated category suggestion. Final verification and complaint handling should be performed by the responsible municipal staff.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Class probabilities")
    for name, probability in sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True):
        left, right = st.columns([5, 1], vertical_alignment="center")
        with left:
            st.markdown(f"**{name}**")
        with right:
            st.markdown(f"**{probability:.1%}**")
        st.progress(probability)

st.markdown('<div class="section-title"><h2>Try an Example</h2></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-kicker">Not sure what to enter? Choose a sample to fill the complaint box, then submit it yourself.</div>',
    unsafe_allow_html=True,
)
example_cols = st.columns(5)
for column, (name, sample) in zip(example_cols, EXAMPLES.items()):
    icon, _, accent = CATEGORY_COPY[name]
    with column:
        st.markdown(
            f'<div class="example-card"><div class="example-title" style="color:{accent}">{icon} &nbsp;{name}</div>'
            f'<div class="example-copy">{sample}</div></div>',
            unsafe_allow_html=True,
        )
        st.button("Use example", key=f"example_{name}", use_container_width=True, on_click=choose_example, args=(sample,))

st.markdown('<div class="section-title"><h2>How It Works</h2></div>', unsafe_allow_html=True)
steps = [
    ("01", "Submit Complaint", "Enter a short description of a municipal issue."),
    ("02", "Text Preprocessing", "The text is cleaned and prepared for the trained model."),
    ("03", "LSTM Classification", "The neural network evaluates the complaint text."),
    ("04", "Category Prediction", "The model suggests one of five categories with probabilities."),
]
step_cols = st.columns(4)
for column, (number, title, description) in zip(step_cols, steps):
    with column:
        st.markdown(
            f'<div class="step-card"><div class="step-number">STEP {number}</div><h3>{title}</h3>'
            f'<div class="category-desc">{description}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div id="about" class="section-title"><h2>About Smart Citizen</h2></div>', unsafe_allow_html=True)
about_left, about_right = st.columns(2)
with about_left:
    st.markdown(
        '<div class="about-card"><h3>Built to understand civic needs</h3>'
        '<p>Smart Citizen uses a Long Short-Term Memory (LSTM) neural network for multi-class text classification. '
        'It was trained on 5,195 original complaint records; 5,179 remained after cleaning.</p></div>',
        unsafe_allow_html=True,
    )
with about_right:
    st.markdown(
        '<div class="about-card"><h3>A helpful first suggestion</h3>'
        '<p>The result is a category suggestion for human review. This demo does not submit complaints to a municipality, '
        'determine urgency, or resolve complaints.</p></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div id="model-information" class="section-title"><h2>Model Information</h2></div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-kicker">Complaint text is converted into numerical sequences. An Embedding layer and LSTM process the sequence; '
    'a Dense softmax output produces probabilities for the five categories.</div>',
    unsafe_allow_html=True,
)
metadata_path = ROOT / "models" / "training_metadata.json"
if MODEL_PATH.is_file() and metadata_path.is_file():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metric_cols = st.columns(4)
    metric_cols[0].metric("Architecture", "LSTM")
    metric_cols[1].metric("Embedding / units", "64 / 64")
    metric_cols[2].metric("Test accuracy", f'{metadata["test_accuracy"]:.2%}')
    metric_cols[3].metric("Test macro F1", f'{metadata["test_macro_f1"]:.2%}')
    st.caption(
        f'Test set: {metadata["split_rows"]["test"]} records · '
        f'{metadata["architecture"]} · results are not a guarantee of real-world performance.'
    )
else:
    st.info("Model evaluation metadata is unavailable in this deployment.")

st.markdown(
    '<div class="footer"><b>Smart Citizen</b> · AI-powered municipal complaint classification'
    '<br>Academic project demonstration · Not affiliated with or endorsed by a municipality.'
    '<br><a href="#home">Home</a> &nbsp;·&nbsp; <a href="#about">About</a> &nbsp;·&nbsp; '
    '<a href="#model-information">Model Information</a> &nbsp;·&nbsp; Python, Streamlit, TensorFlow and Keras</div>',
    unsafe_allow_html=True,
)
