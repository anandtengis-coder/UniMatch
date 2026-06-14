import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "nn.joblib"
DATA_PATH = BASE_DIR / "universities_dataset.csv"

FEATURES = [
    "Country/Territory",
    "Size",
    "Focus",
    "Research",
    "Status",
    "Weather",
    "Price",
    "Major",
    "MBTI",
]

SIZE_OPTIONS = ["L", "M", "XL", "S"]
FOCUS_OPTIONS = [
    "Fully Comprehensive",
    "Comprehensive",
    "Focused",
    "Specialist",
]
RESEARCH_OPTIONS = ["Very high", "High", "Medium", "Low"]
STATUS_OPTIONS = ["Public", "Private not for Profit", "Private for Profit"]
WEATHER_OPTIONS = ["Mild", "Sunny", "Rainy", "Snowy", "Cloudy"]
MBTI_OPTIONS = [
    "INTJ", "INTP", "ENTJ", "ENTP",
    "ISTJ", "ESTJ", "ESFJ", "ISFJ",
    "INFJ", "ENFJ", "INFP", "ENFP",
    "ISTP", "ESTP", "ESFP", "ISFP",
]

RESEARCH_MAP = {
    "Very high": "Very High",
    "High": "High",
    "Medium": "Medium",
    "Low": "Low",
}


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    dataset = pd.read_csv(DATA_PATH)
    dataset["Research"] = dataset["Research"].astype(str).str.strip()
    return model, dataset


@st.cache_resource
def build_preprocessor(_dataset: pd.DataFrame, _model):
    training_rows = []
    for name in _model.classes_:
        match = _dataset[_dataset["Institution Name"] == name]
        if not match.empty:
            training_rows.append(match.iloc[0])

    train_df = pd.DataFrame(training_rows)
    encoders = {}
    matrix = np.zeros((len(train_df), len(FEATURES)), dtype=float)

    for idx, feature in enumerate(FEATURES):
        if feature == "Price":
            matrix[:, idx] = train_df[feature].astype(float).values
            continue

        encoder = LabelEncoder().fit(_dataset[feature].astype(str))
        matrix[:, idx] = encoder.transform(train_df[feature].astype(str))
        encoders[feature] = encoder

    scaler = StandardScaler().fit(matrix)
    return encoders, scaler


def resolve_text(value: str, choices: list[str]) -> str:
    cleaned = value.strip()
    if not cleaned:
        return choices[0]

    lowered = {item.lower(): item for item in choices}
    if cleaned.lower() in lowered:
        return lowered[cleaned.lower()]

    match = difflib.get_close_matches(cleaned, choices, n=1, cutoff=0.45)
    return match[0] if match else cleaned


def encode_value(feature: str, raw_value, encoders: dict) -> float:
    if feature == "Price":
        return float(raw_value)

    if feature == "Research":
        raw_value = RESEARCH_MAP.get(str(raw_value), str(raw_value))

    text = str(raw_value).strip()
    encoder = encoders[feature]
    if text in encoder.classes_:
        return float(encoder.transform([text])[0])
    return float(len(encoder.classes_))


def build_feature_vector(form: dict, encoders: dict, scaler: StandardScaler) -> np.ndarray:
    row = [encode_value(feature, form[feature], encoders) for feature in FEATURES]
    return scaler.transform(np.array(row, dtype=float).reshape(1, -1))


def distance_to_score(distances: np.ndarray) -> list[int]:
    if len(distances) == 0:
        return []
    min_d = float(np.min(distances))
    max_d = float(np.max(distances))
    span = max(max_d - min_d, 1e-9)
    scores = []
    for distance in distances:
        score = 98 - ((float(distance) - min_d) / span * 25)
        scores.append(int(max(55, min(99, round(score)))))
    return scores


def recommend_universities(model, dataset, vector, target_country: str, top_k: int = 8):
    total_classes = len(model.classes_)
    distances, indices = model.kneighbors(vector, n_neighbors=total_classes)

    raw_recommendations = []
    
    for idx, distance in zip(indices[0], distances[0]):
        name = model.classes_[idx]
        row = dataset[dataset["Institution Name"] == name]
        if row.empty:
            continue

        item = row.iloc[0]
        item_country = str(item["Country/Territory"]).strip()
        
        if item_country.lower() != target_country.strip().lower():
            continue

        raw_recommendations.append({
            "name": name,
            "distance": distance,
            "country": item_country,
            "status": str(item["Status"]),
            "price": int(item["Price"]),
            "major": str(item["Major"]),
            "mbti": str(item["MBTI"]),
        })

    final_recommendations = raw_recommendations[:top_k]
    
    if final_recommendations:
        filtered_distances = np.array([r["distance"] for r in final_recommendations])
        scores = distance_to_score(filtered_distances)
        for rank, (rec, score) in enumerate(zip(final_recommendations, scores), start=1):
            rec["rank"] = rank
            rec["score"] = score
            del rec["distance"]

    return final_recommendations


def inject_styles(dark_mode: bool) -> None:
    if dark_mode:
        bg = "#070b16"
        panel = "#10182b"
        panel_alt = "#0d1424"
        text = "#e5ecff"
        muted = "#93a4c3"
        accent = "#6d7cff"
        accent_soft = "#9aa6ff"
        border = "#1f2a44"
        input_bg = "#0b1220"
        glow = "rgba(109, 124, 255, 0.18)"
    else:
        bg = "#f4f7ff"
        panel = "#ffffff"
        panel_alt = "#eef3ff"
        text = "#0f172a"
        muted = "#64748b"
        accent = "#4f46e5"
        accent_soft = "#6366f1"
        border = "#dbe3f3"
        input_bg = "#ffffff"
        glow = "rgba(79, 70, 229, 0.12)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

        html, body, [data-testid="stAppViewContainer"] {{
            background: radial-gradient(circle at top right, {glow}, transparent 35%), {bg};
            color: {text};
            font-family: "Space Grotesk", sans-serif;
        }}

        [data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px; }}

        .brand-title {{ font-size: 1.9rem; font-weight: 700; letter-spacing: -0.03em; color: {text}; }}
        .brand-subtitle {{ font-size: 0.85rem; color: {muted}; }}

        .status-chip {{
            display: inline-flex; align-items: center; padding: 0.35rem 0.75rem;
            border-radius: 999px; border: 1px solid {border}; background: {panel_alt};
            color: {accent_soft}; font-family: "JetBrains Mono", monospace;
            font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
        }}

        .scroll-panel {{ max-height: calc(100vh - 7rem); overflow-y: auto; padding-right: 0.35rem; }}

        .hero-card {{
            background: linear-gradient(135deg, {panel} 0%, {panel_alt} 100%);
            border: 1px solid {border}; border-radius: 18px; padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }}

        .hero-badge {{
            display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
            background: rgba(109, 124, 255, 0.14); color: {accent_soft};
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; margin-bottom: 0.65rem;
        }}

        .hero-name {{ font-size: 1.75rem; font-weight: 700; margin: 0; color: {text}; }}
        .hero-meta {{ color: {muted}; font-size: 0.92rem; margin-top: 0.35rem; }}

        .pill-row {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.85rem; }}
        .pill {{
            padding: 0.28rem 0.65rem; border-radius: 999px; border: 1px solid {border};
            background: {input_bg}; color: {text}; font-size: 0.75rem;
        }}

        .metric-grid-single {{ display: grid; grid-template-columns: minmax(0, 1fr); max-width: 240px; margin-top: 1rem; }}
        .metric-box {{ border: 1px solid {border}; border-radius: 14px; padding: 0.75rem 0.85rem; background: {input_bg}; }}
        .metric-label {{ font-size: 0.72rem; color: {muted}; text-transform: uppercase; letter-spacing: 0.06em; }}
        .metric-value {{ font-size: 1.15rem; font-weight: 700; margin-top: 0.25rem; color: {text}; }}

        .result-card {{
            border: 1px solid {border}; border-radius: 14px; padding: 0.85rem 0.95rem;
            background: {input_bg}; margin-bottom: 0.75rem;
        }}
        .result-title {{ font-weight: 700; color: {text}; margin-bottom: 0.2rem; }}
        .result-sub {{ color: {muted}; font-size: 0.82rem; }}

        div[data-testid="stSelectbox"] label,
        div[data-testid="stTextInput"] label,
        div[data-testid="stSlider"] label {{
            font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; color: {muted};
        }}

        .stButton > button {{
            width: 100%; border-radius: 12px; border: 1px solid {accent};
            background: linear-gradient(90deg, {accent}, {accent_soft});
            color: white; font-weight: 700; padding: 0.7rem 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="UniMatch KNN",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "recommendations" not in st.session_state:
    st.session_state.recommendations = []
if "last_input" not in st.session_state:
    st.session_state.last_input = {}

inject_styles(st.session_state.dark_mode)

header_left, header_right = st.columns([5.5, 1.5])
with header_left:
    st.markdown(
        """
        <div>
            <div class="brand-title">UniMatch</div>
            <div class="brand-subtitle">KNN-powered university recommendation engine</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    st.session_state.dark_mode = st.toggle(
        "Dark mode",
        value=st.session_state.dark_mode,
        help="Switch between dark and light interface themes",
    )

inject_styles(st.session_state.dark_mode)

model_ready = False
try:
    model, dataset = load_assets()
    encoders, scaler = build_preprocessor(dataset, model)
    model_ready = True
except Exception:
    pass

status = "Model connected" if model_ready else "Model unavailable"
st.markdown(f"<span class='status-chip'>{status}</span>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

left_col, right_col = st.columns([2, 3], gap="large")

with left_col:
    st.markdown("### Preference Controls")
    st.caption("All selectors live on the left (about 40% of the screen).")

    country_suggestions = sorted(dataset["Country/Territory"].dropna().astype(str).unique()) if model_ready else ["United States of America"]
    major_suggestions = sorted(dataset["Major"].dropna().astype(str).unique()) if model_ready else []

    country_input = st.selectbox(
        "Country / Territory",
        options=country_suggestions,
        index=country_suggestions.index("United States of America") if "United States of America" in country_suggestions else 0
    )
    
    size_input = st.selectbox("Size", SIZE_OPTIONS, index=1)
    focus_input = st.selectbox("Focus", FOCUS_OPTIONS, index=1)
    research_input = st.selectbox("Research", RESEARCH_OPTIONS, index=0)
    status_input = st.selectbox("Status", STATUS_OPTIONS, index=0)
    weather_input = st.selectbox("Weather", WEATHER_OPTIONS, index=0)
    
    # Native, default Streamlit slider execution
    price_input = st.slider(
        label="Price (USD/year)",
        min_value=500,
        max_value=63600,
        value=25000,
        step=500
    )
    
    major_input = st.text_input("Major", value="Computer Science")
    
    mbti_input = st.selectbox(
        "MBTI Type",
        options=MBTI_OPTIONS,
        index=0,
    )
    run_prediction = st.button("Find My Universities", use_container_width=True)

with right_col:
    st.markdown('<div class="scroll-panel">', unsafe_allow_html=True)
    st.markdown("### Recommendation Output")
    
    if run_prediction and model_ready:
        resolved_country = resolve_text(country_input, country_suggestions)
        form = {
            "Country/Territory": resolved_country,
            "Size": size_input,
            "Focus": focus_input,
            "Research": research_input,
            "Status": status_input,
            "Weather": weather_input,
            "Price": price_input,
            "Major": resolve_text(major_input, major_suggestions),
            "MBTI": mbti_input,
        }
        vector = build_feature_vector(form, encoders, scaler)
        
        st.session_state.recommendations = recommend_universities(
            model, dataset, vector, target_country=resolved_country, top_k=8
        )
        st.session_state.last_input = form

    recommendations = st.session_state.recommendations
    last_input = st.session_state.last_input

    if not recommendations:
        st.info("Configure your preferences on the left, then click **Find My Universities**.")
    else:
        top = recommendations[0]
        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-badge">Top Recommendation</div>
                <h2 class="hero-name">{top['name']}</h2>
                <div class="hero-meta">{top['country']}</div>
                <div class="pill-row">
                    <span class="pill">{last_input.get('Size', '')}</span>
                    <span class="pill">{last_input.get('Focus', '')}</span>
                    <span class="pill">{last_input.get('Research', '')}</span>
                    <span class="pill">{last_input.get('Weather', '')}</span>
                    <span class="pill">{last_input.get('MBTI', '')}</span>
                </div>
                <div class="metric-grid-single">
                    <div class="metric-box">
                        <div class="metric-label">Match Score</div>
                        <div class="metric-value">{top['score']}%</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Ranked Matches")
        for item in recommendations:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-title">#{item['rank']} · {item['name']}</div>
                    <div class="result-sub">
                        {item['country']} · {item['mbti']} Match
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(item["score"] / 100, text=f"{item['score']}% compatibility")

    st.markdown("</div>", unsafe_allow_html=True)