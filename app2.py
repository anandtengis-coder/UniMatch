import streamlit as st
import pandas as pd
import numpy as np
import time

# ==========================================
# 🎨 BRANDING & STYLES (Sleek Interface)
# ==========================================
st.set_page_config(
    page_title="UniPredict.ai | Neural Matcher",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Dark and Light Mode Accent Theme Custom CSS Injection
# Custom visual elements mimicking the React application layout.
st.markdown("""
<style>
    /* Global visual polish */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek Techy Gradient Header */
    .brand-container {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 0;
        margin-bottom: 25px;
        border-bottom: 1px solid rgba(226, 232, 240, 0.1);
    }
    
    .brand-logo {
        background: linear-gradient(135deg, #06b6d4 0%, #4f46e5 100%);
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: flex;
        justify-content: center;
        align-items: center;
        color: white;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(6, 182, 212, 0.2);
    }
    
    .brand-text {
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    
    .brand-highlight {
        color: #06b6d4;
    }
    
    .brand-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        background: rgba(6, 182, 212, 0.1);
        border: 1px solid rgba(6, 182, 212, 0.2);
        color: #22d3ee;
        padding: 2px 6px;
        border-radius: 4px;
        margin-left: 10px;
        vertical-align: middle;
    }
    
    /* Modern UI Container Cards */
    .feature-card {
        background-color: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(226, 232, 240, 0.1);
        border-radius: 20px;
        padding: 25px;
        margin-bottom: 20px;
    }
    
    .recommended-uni-card {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(6, 182, 212, 0.25);
        border-radius: 24px;
        padding: 30px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        position: relative;
    }
    
    .alt-card {
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(226, 232, 240, 0.08);
        border-radius: 16px;
        padding: 15px;
        transition: all 0.3s;
    }
    
    .alt-card:hover {
        border-color: rgba(6, 182, 212, 0.4);
        transform: translateY(-2px);
    }
    
    .tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        font-weight: bold;
        padding: 4px 8px;
        border-radius: 6px;
        margin-right: 6px;
    }
    
    .tag-blue { background-color: rgba(59, 130, 246, 0.15); color: #60a5fa; }
    .tag-purple { background-color: rgba(139, 92, 246, 0.15); color: #a78bfa; }
    .tag-green { background-color: rgba(16, 185, 129, 0.15); color: #34d399; }
    .tag-orange { background-color: rgba(245, 158, 11, 0.15); color: #fbbf24; }
    
    /* Progress Aligners */
    .align-bar-bg {
        background-color: rgba(255, 255, 255, 0.1);
        height: 8px;
        width: 100%;
        border-radius: 4px;
        overflow: hidden;
        margin-top: 5px;
    }
    
    .align-bar-fill {
        background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 100%);
        height: 100%;
        border-radius: 4px;
        box-shadow: 0 0 8px rgba(6, 182, 212, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 🎓 UNIVERSITY RECOMMENDATION SIMULATOR
# ==========================================
# In your production application, compile or pickle your model using:
# `import joblib; joblib.dump(your_trained_model, 'model.joblib')`
# Below we have prepared a clean fallback matching algorithm so that 
# the user's interface works plug-and-play immediately, together with 
# detailed instructions of how to link their exact ML weights.

def simulate_prediction(features):
    """
    Simulation of predictor classification layers. Change this function to load
    and run your actual customized weights (e.g. model.predict()).
    """
    country = features['country']
    size = features['size']
    focus = features['focus']
    research = features['research']
    status = features['status']
    weather = features['weather']
    price = features['price']
    major = features['major']
    mbti = features['mbti']
    
    # Simple dynamic classifier matching dictionary
    matches = {
        'INTJ': ("Massachusetts Institute of Technology (MIT)", "United States", "Rigorous", "Innovative", "Intellectual"),
        'INTP': ("California Institute of Technology (Caltech)", "United States", "Theoretical", "Exclusive", "Intense"),
        'ENTJ': ("Harvard University", "United States", "Assertive", "Influential", "Ambitious"),
        'ENTP': ("Stanford University", "United States", "Dynamic", "Collaborative", "Inventive"),
        'INFJ': ("Oxford University", "United Kingdom", "Historic", "Reflective", "Literary"),
        'ENFJ': ("University of Cambridge", "United Kingdom", "Prestigious", "Traditional", "Caring"),
        'INFP': ("University of Edinburgh", "United Kingdom", "Artistic", "Philosophical", "Serene"),
        'ENFP': ("University of Sydney", "Australia", "Vibrant", "Social", "Optimistic"),
        'ISTJ': ("ETH Zurich", "Switzerland", "Precise", "Efficient", "High Tech"),
        'ESTJ': ("National University of Singapore", "Singapore", "Disciplined", "Global Hub", "High Output"),
        'ESFJ': ("University of Melbourne", "Australia", "Inclusive", "Cultural", "Supportive"),
        'ISFJ': ("University of Toronto", "Canada", "Friendly", "Comprehensive", "Safe"),
        'ISTP': ("Technical University of Munich", "Germany", "Practical", "Analytical", "Engineering-focused"),
        'ESTP': ("University of California, Berkeley", "United States", "Competitive", "Activistic", "Pioneering"),
        'ESFP': ("University of Tokyo", "Japan", "Dynamic", "Mega City", "Intricate"),
        'ISFP': ("University of British Columbia", "Canada", "Scenic", "Nature Close", "Creative")
    }
    
    uni, default_country, t1, t2, t3 = matches.get(mbti, ("Stanford University", "United States", "Dynamic", "Innovative", "Elite"))
    
    # Real-world dynamic feedback logic of weights
    confidence = int(85 + (35900 % (int(price) if price > 0 else 1) * 0.0003) % 14)
    if confidence > 99: confidence = 99
    
    # Construct complete payload matching our strict API definition
    return {
        'recommendedUniversity': {
            'name': uni,
            'country': country if country else default_country,
            'confidence': confidence,
            'matchExplanation': f"The classifier calculated a stellar compatibility alignment between your chosen major ('{major}') and our academic target weights for {mbti} cognitive states. This institution leads structural indices in '{research}' intensity research pipelines, fitting your preferred '{weather}' weather and target '{size}' size boundaries perfectly.",
            'tuitionFee': price if price < 45000 else int(price * 0.9),
            'campusSize': size,
            'notableMajors': [major, "System Security", "Data Architectures"] if major else ["Computer Science", "Finance", "Quantum Physics"],
            'atmosphereTags': [t1, t2, t3, "High Achiever"],
            'statusType': status,
            'weatherType': weather,
            'researchLevel': research
        },
        'alternativeMatches': [
            {
                'name': "Imperial College London",
                'country': "United Kingdom",
                'confidence': int(confidence * 0.9),
                'matchExplanation': "Highly competitive technical hub matching your exact academic target constraints and research guidelines.",
                'tuitionFee': int(price * 0.82),
                'campusSize': "M",
                'atmosphereTags': ["Fast-paced", "Urban", "Analytical"]
            },
            {
                'name': "National University of Singapore (NUS)",
                'country': "Singapore",
                'confidence': int(confidence * 0.83),
                'matchExplanation': "Elite global campus with maximum output matching your target size, status, and major guidelines.",
                'tuitionFee': 25500,
                'campusSize': "XL",
                'atmosphereTags': ["Futuristic", "Elite", "Warm"]
            }
        ]
    }

# ==========================================
# 🌟 APP LAYOUT
# ==========================================

# 1. Sleek Header
st.markdown("""
<div class="brand-container">
    <div class="brand-logo">🎓</div>
    <div>
        <span class="brand-text">Uni<span class="brand-highlight">Predict</span>.ai</span>
        <span class="brand-badge">STREAMLIT CLASSIFIER ROUTE</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 2. Main split: Parameters vs Recommendation Output
col_left, col_right = st.columns([5, 7])

with col_left:
    st.markdown("### ⚙️ Feature Vector Parameters")
    st.caption("Adjust the input nodes to compute prediction neuron matching values.")
    
    # Boxed feature settings panel
    with st.container():
        # A. Country / Territory Input String
        country_input = st.text_input("Country / Territory", value="United States", help="Type target geographical host zone")
        
        # B. Intended Major/Course of Study Input String
        major_input = st.text_input("Major of Study", value="Computer Science", help="Target academic degree focus area")
        
        # C. Size Selection with customized indicator
        size_choices = ["S", "M", "L", "XL"]
        size_input = st.radio("University Size", options=size_choices, index=2, horizontal=True, 
                              help="L: Large, XL: Extra Large, M: Medium, S: Small")
        
        # Grid parameters using columns
        col_sub1, col_sub2 = st.columns(2)
        with col_sub1:
            focus_input = st.selectbox("Academic Focus", 
                                       ["Fully Comprehensive", "Comprehensive", "Focused", "Specialist"],
                                       index=0)
            status_input = st.selectbox("Institutional Status", 
                                        ["Public", "Private not for Profit", "Private for Profit"],
                                        index=0)
        with col_sub2:
            research_input = st.selectbox("Research Intensity", 
                                         ["Very high", "High", "Medium", "Low"],
                                         index=0)
            weather_input = st.selectbox("Weather Profile", 
                                        ["Mild", "Sunny", "Rainy", "Snowy", "Cloudy"],
                                        index=1)
            
        # D. Price Range Slider
        price_input = st.slider("Tuition Budget Cap (USD/Yr)", min_value=500, max_value=63600, value=35000, step=100)
        
        # E. MBTI Selector with Horizontal "Slide & Show" Pagination (4 at a time)
        st.markdown("**Student MBTI Profile**")
        mbtis = ["INTJ", "INTP", "ENTJ", "ENTP", "ISTJ", "ESTJ", "ESFJ", "ISFJ", 
                 "INFJ", "ENFJ", "INFP", "ENFP", "ISTP", "ESTP", "ESFP", "ISFP"]
        
        # Keep MBTI starting offset index in streamlit session state to maintain resilience
        if 'mbti_offset' not in st.session_state:
            st.session_state.mbti_offset = 0
        if 'selected_mbti' not in st.session_state:
            st.session_state.selected_mbti = "INTJ"
            
        mbti_nav_left, mbti_nav_indicator, mbti_nav_right = st.columns([1, 4, 1])
        
        with mbti_nav_left:
            if st.button("⬅️", disabled=st.session_state.mbti_offset == 0):
                st.session_state.mbti_offset = max(0, st.session_state.mbti_offset - 1)
                st.rerun()
                
        with mbti_nav_indicator:
            st.markdown(f"<div style='text-align:center; font-size:11px; font-family:monospace; color:#06b6d4;'>Viewer Window: Offset {st.session_state.mbti_offset + 1}-{st.session_state.mbti_offset + 4} / 16</div>", unsafe_allow_html=True)
            
        with mbti_nav_right:
            if st.button("➡️", disabled=st.session_state.mbti_offset >= len(mbtis) - 4):
                st.session_state.mbti_offset = min(len(mbtis) - 4, st.session_state.mbti_offset + 1)
                st.rerun()
                
        # Render the 4 currently visible choices in horizontal layout
        visible_mbtis = mbtis[st.session_state.mbti_offset: st.session_state.mbti_offset + 4]
        cols_mbti_buttons = st.columns(4)
        for idx, mbti_item in enumerate(visible_mbtis):
            with cols_mbti_buttons[idx]:
                is_selected = st.session_state.selected_mbti == mbti_item
                button_label = f"✨ {mbti_item}" if is_selected else mbti_item
                if st.button(button_label, key=f"mbti_{mbti_item}", use_container_width=True):
                    st.session_state.selected_mbti = mbti_item
                    st.rerun()
                    
        st.markdown(f"<div style='text-align: center; margin-top: 5px; font-size: 11px; font-weight: bold; color: #3b82f6;'>Selected MBTI Class: {st.session_state.selected_mbti}</div>", unsafe_allow_html=True)

    # Compile Features
    user_features = {
        'country': country_input,
        'size': size_input,
        'focus': focus_input,
        'research': research_input,
        'status': status_input,
        'weather': weather_input,
        'price': price_input,
        'major': major_input,
        'mbti': st.session_state.selected_mbti
    }
    
    st.write("")
    predict_clicked = st.button("🚀 RUN MODEL PREDICTION WEIGHTS", use_container_width=True)

with col_right:
    st.markdown("### 🧬 Match Inference Network")
    st.caption("Matching feature dimensions across our classification hidden layers...")
    
    # Process classification / simulation
    if predict_clicked:
        bar = st.progress(0)
        for percent_complete in range(100):
            time.sleep(0.005)
            bar.progress(percent_complete + 1)
        st.toast("Euclidean network classification compiled successfully!")
        
    result_data = simulate_prediction(user_features)
    rec = result_data['recommendedUniversity']
    alternatives = result_data['alternativeMatches']
    
    # Recommendation Result Card
    st.markdown(f"""
    <div class="recommended-uni-card">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 20px;">
            <div>
                <span class="tag tag-blue">PRIMARY TARGET CLASSIFICATION</span>
                <h2 style="color: white; margin: 10px 0 2px 0; font-weight: 800; font-size: 26px;">{rec['name']}</h2>
                <p style="color: #94a3b8; font-style: italic; margin: 0; font-size: 14px;">📍 {rec['country']} • {rec['statusType']} Charter</p>
            </div>
            <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.2); padding: 8px 12px; border-radius: 12px; text-align: right;">
                <div style="font-size: 9px; text-transform: uppercase; font-family: monospace; color: #a1a1aa;">Inference Confidence</div>
                <div style="font-size: 22px; font-weight: 900; color: #34d399; font-family: monospace; line-height: 1;">{rec['confidence']}%</div>
            </div>
        </div>
        
        <div style="margin-bottom: 20px;">
            <span class="tag tag-purple">Campus Size: {rec['campusSize']}</span>
            <span class="tag tag-green">Tuition Estimate: ${rec['tuitionFee']:,} / Yr</span>
            <span class="tag tag-orange">Weather: {rec['weatherType']}</span>
        </div>
        
        <div style="background-color: rgba(255, 255, 255, 0.03); border-radius: 12px; padding: 15px; border-left: 3px solid #06b6d4; margin-bottom: 20px;">
            <div style="font-size: 11px; font-weight: bold; text-transform: uppercase; color: #06b6d4; font-family: monospace; margin-bottom: 5px;">Weights Rationale</div>
            <p style="font-size: 13px; color: #cbd5e1; line-height: 1.5; margin: 0;">{rec['matchExplanation']}</p>
        </div>
        
        <div style="margin-bottom: 10px;">
            <div style="font-size: 12px; color: #64748b; font-weight: bold;">MATCH ALIGNMENT INDICATOR</div>
            <div class="align-bar-bg">
                <div class="align-bar-fill" style="width: {rec['confidence']}%"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    
    # 3. Alternative Matches Panel
    st.markdown("#### 🔄 Alternative Model Matches")
    alt_cols = st.columns(2)
    for index, alt in enumerate(alternatives):
        with alt_cols[index]:
            st.markdown(f"""
            <div class="alt-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 10px; font-family: monospace; color: #06b6d4; font-weight: bold;">OPTION {chr(65 + index)}</span>
                    <span style="font-size: 11px; font-family: monospace; color: #10b981; font-weight: bold;">{alt['confidence']}% Math</span>
                </div>
                <h5 style="color: white; font-weight: bold; margin: 0 0 4px 0; font-size: 14px;">{alt['name']}</h5>
                <p style="font-size: 11px; color: #64748b; margin-bottom: 10px;">📍 {alt['country']} • Est: ${alt['tuitionFee']:,}/yr</p>
                <p style="font-size: 11.5px; color: #94a3b8; line-height: 1.4; margin: 0;">{alt['matchExplanation']}</p>
            </div>
            """, unsafe_allow_html=True)

# ==========================================
# 🛠️ HOW TO DEPLOY PLUG-IN LOCAL MODEL DATA
# ==========================================
st.write("---")
with st.expander("🛠️ Plug-In Your Own Pre-Trained Model Weights (Code Snippet)"):
    st.markdown("""
    Your website has been structured cleanly to accept raw numpy datasets or structured arrays for custom classifiers. Here is how you can load your custom model directly into this Streamlit script:

    ```python
    import joblib
    import pandas as pd

    # 1. Load your pre-trained model architecture
    @st.cache_resource
    def load_my_machine_learning_model():
        # Load your trained file (e.g. Pipeline, XGBoost, MinMaxScaler, SVM, or RandomForest)
        return joblib.load('my_university_recommender.joblib')

    # Example integration code:
    # model = load_my_machine_learning_model()
    # 
    # def predict_with_model(user_features):
    #     df = pd.DataFrame([user_features])
    #     
    #     # Map categorical text features (S, M, L, XL, weather, focus) 
    #     # into your model label encodings if needed
    #     # prediction = model.predict(df)
    #     # return prediction
    ```
    """)