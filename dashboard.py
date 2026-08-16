import streamlit as st
import requests
import json
import time
import plotly.graph_objects as go

# --- Page Config ---
st.set_page_config(
    page_title="TemporalShield Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { background-color: #0d1117; }
    
    .stApp {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    }
    
    /* Header styling */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 50%, #f778ba 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #8b949e;
        text-align: center;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #161b22 0%, #1c2333 100%);
        border: 1px solid #30363d;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .metric-card:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(88,166,255,0.15);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .safe-color { color: #3fb950; }
    .hallucinated-color { color: #f85149; }
    .neutral-color { color: #58a6ff; }
    .score-color { color: #bc8cff; }
    
    /* Result card */
    .result-card {
        background: linear-gradient(145deg, #161b22 0%, #1c2333 100%);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .result-safe { border-left-color: #3fb950; }
    .result-hallucinated { border-left-color: #f85149; }
    
    /* Timeline item */
    .timeline-item {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        transition: all 0.2s ease;
    }
    .timeline-item:hover {
        border-color: #58a6ff;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #238636 0%, #2ea043 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2ea043 0%, #3fb950 100%);
        box-shadow: 0 4px 15px rgba(46,160,67,0.4);
    }
    
    /* Text input */
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        color: #c9d1d9;
    }
    
    /* Divider */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #58a6ff, #bc8cff, transparent);
        border: none;
        margin: 2rem 0;
    }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- Session State Init ---
if "history" not in st.session_state:
    st.session_state.history = []
if "total_safe" not in st.session_state:
    st.session_state.total_safe = 0
if "total_hallucinated" not in st.session_state:
    st.session_state.total_hallucinated = 0

API_URL = "http://127.0.0.1:8000"

# --- Helper Functions ---
def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200
    except:
        return False

def evaluate_frame(frame_id, vlm_text):
    payload = {
        "frame_id": frame_id,
        "image_base64": "dummy_base64_for_testing",
        "vlm_text": vlm_text
    }
    try:
        r = requests.post(f"{API_URL}/evaluate", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def create_tcs_gauge(score):
    """Create a beautiful gauge chart for TCS score."""
    if score >= 0.7:
        bar_color = "#3fb950"
    elif score >= 0.4:
        bar_color = "#d29922"
    else:
        bar_color = "#f85149"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"size": 48, "color": "#c9d1d9"}, "suffix": ""},
        gauge={
            "axis": {"range": [0, 1], "tickwidth": 1, "tickcolor": "#30363d",
                     "tickfont": {"color": "#8b949e"}},
            "bar": {"color": bar_color, "thickness": 0.7},
            "bgcolor": "#161b22",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 0.4], "color": "rgba(248,81,73,0.1)"},
                {"range": [0.4, 0.7], "color": "rgba(210,153,34,0.1)"},
                {"range": [0.7, 1], "color": "rgba(63,185,80,0.1)"}
            ],
            "threshold": {
                "line": {"color": "#58a6ff", "width": 3},
                "thickness": 0.8,
                "value": 0.7
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#c9d1d9"},
        height=250,
        margin=dict(l=30, r=30, t=30, b=10)
    )
    return fig

def create_history_chart():
    """Create a line chart showing TCS scores over time."""
    if not st.session_state.history:
        return None
    
    frames = [h["frame_id"] for h in st.session_state.history]
    scores = [h["tcs_score"] for h in st.session_state.history]
    colors = ["#3fb950" if h["status"] == "safe" else "#f85149" for h in st.session_state.history]
    
    fig = go.Figure()
    
    # Area fill
    fig.add_trace(go.Scatter(
        x=frames, y=scores,
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.05)",
        line=dict(color="#58a6ff", width=2.5, shape="spline"),
        mode="lines+markers",
        marker=dict(size=10, color=colors, line=dict(width=2, color="#0d1117")),
        hovertemplate="<b>%{x}</b><br>TCS: %{y:.2f}<extra></extra>"
    ))
    
    # Threshold line
    fig.add_hline(y=0.7, line_dash="dash", line_color="#d29922", opacity=0.5,
                  annotation_text="Threshold (0.7)", annotation_font_color="#d29922")
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(48,54,61,0.3)", title="Frames",
                   title_font_color="#8b949e", tickfont_color="#8b949e"),
        yaxis=dict(gridcolor="rgba(48,54,61,0.3)", title="TCS Score",
                   title_font_color="#8b949e", tickfont_color="#8b949e",
                   range=[0, 1.1]),
        font=dict(color="#c9d1d9"),
        height=300,
        margin=dict(l=40, r=20, t=20, b=40),
        showlegend=False
    )
    return fig

# ===========================
#        SIDEBAR
# ===========================
with st.sidebar:
    st.markdown("### 🛡️ TemporalShield")
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    
    # API Status
    api_ok = check_api_health()
    if api_ok:
        st.success("🟢 API Server: Connected")
    else:
        st.error("🔴 API Server: Offline")
        st.caption("Run: `uvicorn app.main:app --reload`")
    
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    
    # Quick Test Scenarios
    st.markdown("### ⚡ Quick Test Scenarios")
    
    if st.button("🚗 Run Demo Sequence", use_container_width=True):
        demo_frames = [
            ("demo_1", "A red car is driving down the street."),
            ("demo_2", "The red car is approaching a traffic light."),
            ("demo_3", "The red car has stopped at the red light."),
            ("demo_4", "A giant purple dragon is flying over the red car."),
            ("demo_5", "The red car starts moving as the light turns green."),
        ]
        
        progress = st.progress(0, text="Running demo...")
        for i, (fid, text) in enumerate(demo_frames):
            result = evaluate_frame(fid, text)
            if "error" not in result:
                st.session_state.history.append(result)
                if result["status"] == "safe":
                    st.session_state.total_safe += 1
                else:
                    st.session_state.total_hallucinated += 1
            progress.progress((i + 1) / len(demo_frames), text=f"Processing {fid}...")
            time.sleep(0.3)
        progress.empty()
        st.success("Demo complete!")
        st.rerun()
    
    if st.button("🧹 Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.total_safe = 0
        st.session_state.total_hallucinated = 0
        st.rerun()
    
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.caption("Built with FastAPI + Groq + ChromaDB")

# ===========================
#        MAIN CONTENT
# ===========================

# Hero Header
st.markdown('<h1 class="hero-title">🛡️ TemporalShield Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Real-Time Sliding-Window Guardrails & Temporal Hallucination Interceptor for Vision Models</p>', unsafe_allow_html=True)

# --- Metrics Row ---
total = st.session_state.total_safe + st.session_state.total_hallucinated
avg_tcs = sum(h["tcs_score"] for h in st.session_state.history) / len(st.session_state.history) if st.session_state.history else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Total Evaluations</div>
        <div class="metric-value neutral-color">{total}</div>
    </div>''', unsafe_allow_html=True)
with col2:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Safe Frames</div>
        <div class="metric-value safe-color">{st.session_state.total_safe}</div>
    </div>''', unsafe_allow_html=True)
with col3:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Hallucinated</div>
        <div class="metric-value hallucinated-color">{st.session_state.total_hallucinated}</div>
    </div>''', unsafe_allow_html=True)
with col4:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Avg TCS Score</div>
        <div class="metric-value score-color">{avg_tcs:.2f}</div>
    </div>''', unsafe_allow_html=True)

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# --- Manual Evaluation Section ---
st.markdown("### 🔍 Evaluate a Frame")

eval_col1, eval_col2 = st.columns([1, 2])

with eval_col1:
    frame_id = st.text_input("Frame ID", value=f"frame_{len(st.session_state.history) + 1}", 
                              placeholder="e.g., frame_001")

with eval_col2:
    vlm_text = st.text_area("VLM Text (What the Vision Model described)", 
                             placeholder="e.g., A red car is parked on the street.",
                             height=80)

if st.button("🚀 Evaluate", use_container_width=True):
    if vlm_text.strip():
        with st.spinner("⏳ Evaluating with Groq LLM Judge..."):
            result = evaluate_frame(frame_id, vlm_text)
        
        if "error" in result:
            st.error(f"❌ Error: {result['error']}")
        else:
            st.session_state.history.append(result)
            if result["status"] == "safe":
                st.session_state.total_safe += 1
            else:
                st.session_state.total_hallucinated += 1
            
            # Display result
            status_class = "result-safe" if result["status"] == "safe" else "result-hallucinated"
            status_emoji = "✅ SAFE" if result["status"] == "safe" else "🚨 HALLUCINATED"
            
            st.markdown(f'''
            <div class="result-card {status_class}">
                <h3 style="color: #c9d1d9; margin-top: 0;">Frame: {result["frame_id"]} — {status_emoji}</h3>
                <p style="color: #8b949e;">TCS Score: <strong style="color: #bc8cff;">{result["tcs_score"]}</strong> | 
                Latency: <strong style="color: #58a6ff;">{result["processing_time_ms"]}ms</strong></p>
                <p style="color: #c9d1d9;">{result["reasoning"]}</p>
            </div>''', unsafe_allow_html=True)
            
            # Show gauge
            fig = create_tcs_gauge(result["tcs_score"])
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Please enter VLM text to evaluate.")

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# --- TCS History Chart ---
if st.session_state.history:
    st.markdown("### 📊 TCS Score Timeline")
    fig = create_history_chart()
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    
    # --- Evaluation History ---
    st.markdown("### 📜 Evaluation History")
    
    for item in reversed(st.session_state.history):
        status_emoji = "✅" if item["status"] == "safe" else "🚨"
        status_color = "#3fb950" if item["status"] == "safe" else "#f85149"
        
        st.markdown(f'''
        <div class="timeline-item">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #c9d1d9; font-weight: 600;">{status_emoji} {item["frame_id"]}</span>
                <span style="color: {status_color}; font-weight: 600;">{item["status"].upper()} (TCS: {item["tcs_score"]})</span>
            </div>
            <p style="color: #8b949e; margin: 0.5rem 0 0 0; font-size: 0.9rem;">{item["reasoning"][:150]}...</p>
        </div>''', unsafe_allow_html=True)
else:
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: #8b949e;">
        <p style="font-size: 3rem;">🛡️</p>
        <p style="font-size: 1.2rem;">No evaluations yet. Use the form above or run the demo sequence from the sidebar.</p>
    </div>
    """, unsafe_allow_html=True)
