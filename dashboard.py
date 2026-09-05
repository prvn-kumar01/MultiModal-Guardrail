import streamlit as st
import requests
import json
import time
import base64
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Page Config ---
st.set_page_config(
    page_title="MultiModel-Guardrail Dashboard",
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
    .sfs-color { color: #f0883e; }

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

    /* Score breakdown */
    .score-breakdown {
        display: flex;
        gap: 1.5rem;
        margin: 1rem 0;
    }
    .score-item {
        background: #0d1117;
        border-radius: 10px;
        padding: 0.8rem 1.2rem;
        text-align: center;
        flex: 1;
        border: 1px solid #30363d;
    }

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
FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")

# --- Helper Functions ---
def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            return r.json()
        return None
    except:
        return None

def load_fixture_image(filename):
    """Load a test fixture image as base64."""
    filepath = os.path.join(FIXTURES_DIR, filename)
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None

def evaluate_frame(frame_id, vlm_text, image_base64):
    payload = {
        "frame_id": frame_id,
        "image_base64": image_base64,
        "vlm_text": vlm_text
    }
    try:
        r = requests.post(f"{API_URL}/evaluate", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def create_dual_gauge(sfs_score, tcs_score, combined_score):
    """Create dual gauge charts for SFS and TCS + combined indicator."""
    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}]],
        subplot_titles=["Spatial (SFS)", "Temporal (TCS)", "Combined"]
    )

    def get_color(score):
        if score >= 0.7: return "#3fb950"
        elif score >= 0.4: return "#d29922"
        else: return "#f85149"

    gauge_config = {
        "axis": {"range": [0, 1], "tickwidth": 1, "tickcolor": "#30363d",
                 "tickfont": {"color": "#8b949e"}},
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

    # SFS Gauge
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=sfs_score,
        number={"font": {"size": 36, "color": "#c9d1d9"}},
        gauge={**gauge_config, "bar": {"color": get_color(sfs_score), "thickness": 0.7}},
    ), row=1, col=1)

    # TCS Gauge
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=tcs_score,
        number={"font": {"size": 36, "color": "#c9d1d9"}},
        gauge={**gauge_config, "bar": {"color": get_color(tcs_score), "thickness": 0.7}},
    ), row=1, col=2)

    # Combined Gauge
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=combined_score,
        number={"font": {"size": 36, "color": "#c9d1d9"}},
        gauge={**gauge_config, "bar": {"color": get_color(combined_score), "thickness": 0.7}},
    ), row=1, col=3)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#c9d1d9"},
        height=250,
        margin=dict(l=30, r=30, t=40, b=10)
    )
    return fig

def create_history_chart():
    """Create a line chart showing all scores over time."""
    if not st.session_state.history:
        return None

    frames = [h["frame_id"] for h in st.session_state.history]
    sfs_scores = [h.get("sfs_score", 0) for h in st.session_state.history]
    tcs_scores = [h.get("tcs_score", 0) for h in st.session_state.history]
    combined_scores = [h.get("combined_score", 0) for h in st.session_state.history]

    fig = go.Figure()

    # SFS line
    fig.add_trace(go.Scatter(
        x=frames, y=sfs_scores,
        line=dict(color="#f0883e", width=2, shape="spline"),
        mode="lines+markers",
        marker=dict(size=8, color="#f0883e", line=dict(width=1.5, color="#0d1117")),
        name="SFS (Spatial)",
        hovertemplate="<b>%{x}</b><br>SFS: %{y:.2f}<extra></extra>"
    ))

    # TCS line
    fig.add_trace(go.Scatter(
        x=frames, y=tcs_scores,
        line=dict(color="#bc8cff", width=2, shape="spline"),
        mode="lines+markers",
        marker=dict(size=8, color="#bc8cff", line=dict(width=1.5, color="#0d1117")),
        name="TCS (Temporal)",
        hovertemplate="<b>%{x}</b><br>TCS: %{y:.2f}<extra></extra>"
    ))

    # Combined line
    fig.add_trace(go.Scatter(
        x=frames, y=combined_scores,
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.05)",
        line=dict(color="#58a6ff", width=2.5, shape="spline"),
        mode="lines+markers",
        marker=dict(
            size=10,
            color=["#3fb950" if h.get("status") == "safe" else "#f85149" for h in st.session_state.history],
            line=dict(width=2, color="#0d1117")
        ),
        name="Combined",
        hovertemplate="<b>%{x}</b><br>Combined: %{y:.2f}<extra></extra>"
    ))

    # Threshold line
    fig.add_hline(y=0.7, line_dash="dash", line_color="#d29922", opacity=0.5,
                  annotation_text="Threshold (0.7)", annotation_font_color="#d29922")

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(48,54,61,0.3)", title="Frames",
                   title_font_color="#8b949e", tickfont_color="#8b949e"),
        yaxis=dict(gridcolor="rgba(48,54,61,0.3)", title="Score",
                   title_font_color="#8b949e", tickfont_color="#8b949e",
                   range=[0, 1.1]),
        font=dict(color="#c9d1d9"),
        height=350,
        margin=dict(l=40, r=20, t=20, b=40),
        legend=dict(
            bgcolor="rgba(22,27,34,0.8)",
            bordercolor="#30363d",
            font=dict(color="#c9d1d9")
        )
    )
    return fig

# ===========================
#        SIDEBAR
# ===========================
with st.sidebar:
    st.markdown("### 🛡️ MultiModel-Guardrail v2.0")
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # API Status
    health = check_api_health()
    if health:
        st.success("🟢 API Server: Connected")
        judges = health.get("judges", {})
        st.caption(f"Spatial: `{judges.get('spatial', 'N/A')}`")
        st.caption(f"Temporal: `{judges.get('temporal', 'N/A')}`")
    else:
        st.error("🔴 API Server: Offline")
        st.caption("Run: `uvicorn app.main:app --reload`")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Quick Test Scenarios
    st.markdown("### ⚡ Quick Test Scenarios")

    if st.button("🚗 Run Demo Sequence", use_container_width=True):
        demo_frames = [
            ("demo_1", "A red car is driving down a suburban street with trees.", "car_on_street.jpg"),
            ("demo_2", "The red car is stopped at a traffic light showing red.", "traffic_light.jpg"),
            ("demo_3", "Several cars are parked in an outdoor parking lot.", "parking_lot.jpg"),
            ("demo_4", "A giant purple dragon is flying over the empty road.", "empty_road.jpg"),  # Hallucination!
            ("demo_5", "An empty road stretches into the distance with trees on both sides.", "empty_road.jpg"),
        ]

        progress = st.progress(0, text="Running demo...")
        for i, (fid, text, img_file) in enumerate(demo_frames):
            img_b64 = load_fixture_image(img_file)
            if not img_b64:
                img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
            result = evaluate_frame(fid, text, img_b64)
            if "error" not in result:
                st.session_state.history.append(result)
                if result["status"] == "safe":
                    st.session_state.total_safe += 1
                else:
                    st.session_state.total_hallucinated += 1
            progress.progress((i + 1) / len(demo_frames), text=f"Processing {fid}...")
            time.sleep(0.5)
        progress.empty()
        st.success("Demo complete!")
        st.rerun()

    if st.button("🧹 Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.total_safe = 0
        st.session_state.total_hallucinated = 0
        st.rerun()

    if st.button("🧠 Reset Vector Memory (ChromaDB)", use_container_width=True):
        try:
            r = requests.post(f"{API_URL}/reset-memory", timeout=5)
            if r.status_code == 200:
                st.success("ChromaDB Memory Cleared!")
            else:
                st.warning("Could not clear memory.")
        except Exception as ex:
            st.error(f"Error resetting memory: {ex}")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.caption("Built with FastAPI + Groq Vision + ChromaDB")

# ===========================
#        MAIN CONTENT
# ===========================

# Hero Header
st.markdown('<h1 class="hero-title">🛡️ MultiModel-Guardrail Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Dual-Judge Multimodal Guardrails — Spatial Faithfulness + Temporal Consistency</p>', unsafe_allow_html=True)

# --- Metrics Row ---
total = st.session_state.total_safe + st.session_state.total_hallucinated
avg_sfs = sum(h.get("sfs_score", 0) for h in st.session_state.history) / len(st.session_state.history) if st.session_state.history else 0
avg_tcs = sum(h.get("tcs_score", 0) for h in st.session_state.history) / len(st.session_state.history) if st.session_state.history else 0
avg_combined = sum(h.get("combined_score", 0) for h in st.session_state.history) / len(st.session_state.history) if st.session_state.history else 0

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Evaluations</div>
        <div class="metric-value neutral-color">{total}</div>
    </div>''', unsafe_allow_html=True)
with col2:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Safe</div>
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
        <div class="metric-label">Avg SFS</div>
        <div class="metric-value sfs-color">{avg_sfs:.2f}</div>
    </div>''', unsafe_allow_html=True)
with col5:
    st.markdown(f'''
    <div class="metric-card">
        <div class="metric-label">Avg TCS</div>
        <div class="metric-value score-color">{avg_tcs:.2f}</div>
    </div>''', unsafe_allow_html=True)

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# --- TABS INTERFACE ---
tab_single, tab_video, tab_memory = st.tabs(["🔍 Single Frame Evaluation", "🎥 Video Stream Evaluator", "🧠 Vector Memory Inspector"])

# ============================================================
# TAB 1: SINGLE FRAME EVALUATION
# ============================================================
with tab_single:
    st.markdown("### 🔍 Evaluate a Single Frame")
    eval_col1, eval_col2 = st.columns([1, 2])

    with eval_col1:
        frame_id = st.text_input("Frame ID", value=f"frame_{len(st.session_state.history) + 1}",
                                  placeholder="e.g., frame_001")

        # Image upload
        uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png", "webp"],
                                          help="Upload the frame image for spatial evaluation", key="single_upload")
        if uploaded_file:
            image_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
            uploaded_file.seek(0)  # Reset for display
            st.image(uploaded_file, caption="Uploaded Frame", use_container_width=True)
        else:
            image_b64 = None

    with eval_col2:
        vlm_text = st.text_area("VLM Text (What the Vision Model described)",
                                 placeholder="e.g., A red car is parked on the street.",
                                 height=100)

        # Quick image selector from fixtures
        st.caption("Or use a test fixture image:")
        fixture_cols = st.columns(4)
        fixture_images = ["car_on_street.jpg", "traffic_light.jpg", "parking_lot.jpg", "empty_road.jpg"]
        fixture_labels = ["🚗 Car", "🚦 Traffic", "🅿️ Parking", "🛣️ Road"]

        for i, (img_file, label) in enumerate(zip(fixture_images, fixture_labels)):
            with fixture_cols[i]:
                if st.button(label, key=f"fix_{i}", use_container_width=True):
                    image_b64 = load_fixture_image(img_file)
                    st.session_state["selected_fixture"] = img_file

        # Show selected fixture
        if "selected_fixture" in st.session_state and not uploaded_file:
            fixture_path = os.path.join(FIXTURES_DIR, st.session_state["selected_fixture"])
            if os.path.exists(fixture_path):
                image_b64 = load_fixture_image(st.session_state["selected_fixture"])

    if st.button("🚀 Evaluate Frame", use_container_width=True, key="btn_eval_single"):
        if vlm_text.strip() and image_b64:
            with st.spinner("⏳ Running Dual-Judge Evaluation (Spatial + Temporal)..."):
                result = evaluate_frame(frame_id, vlm_text, image_b64)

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
                    <div class="score-breakdown">
                        <div class="score-item">
                            <div style="color: #8b949e; font-size: 0.75rem;">SPATIAL (SFS)</div>
                            <div style="color: #f0883e; font-size: 1.5rem; font-weight: 700;">{result["sfs_score"]}</div>
                        </div>
                        <div class="score-item">
                            <div style="color: #8b949e; font-size: 0.75rem;">TEMPORAL (TCS)</div>
                            <div style="color: #bc8cff; font-size: 1.5rem; font-weight: 700;">{result["tcs_score"]}</div>
                        </div>
                        <div class="score-item">
                            <div style="color: #8b949e; font-size: 0.75rem;">COMBINED</div>
                            <div style="color: #58a6ff; font-size: 1.5rem; font-weight: 700;">{result["combined_score"]}</div>
                        </div>
                        <div class="score-item">
                            <div style="color: #8b949e; font-size: 0.75rem;">LATENCY</div>
                            <div style="color: #c9d1d9; font-size: 1.5rem; font-weight: 700;">{result["processing_time_ms"]}ms</div>
                        </div>
                    </div>
                    <p style="color: #f0883e; margin: 0.5rem 0 0.2rem;">🔍 Spatial: {result["spatial_reasoning"]}</p>
                    <p style="color: #bc8cff; margin: 0;">⏱️ Temporal: {result["temporal_reasoning"]}</p>
                </div>''', unsafe_allow_html=True)

                # Show dual gauges
                fig = create_dual_gauge(result["sfs_score"], result["tcs_score"], result["combined_score"])
                st.plotly_chart(fig, use_container_width=True)
        elif not image_b64:
            st.warning("⚠️ Please upload an image or select a test fixture.")
        else:
            st.warning("⚠️ Please enter VLM text to evaluate.")

# ============================================================
# TAB 2: REAL-TIME VIDEO STREAM EVALUATION
# ============================================================
with tab_video:
    st.markdown("### 🎥 Live Video Stream & Frame Extraction Evaluator")
    st.caption("Upload an MP4 video or select sample frames to evaluate the guardrail in real-time.")

    vid_col1, vid_col2 = st.columns([1, 1])
    with vid_col1:
        video_file = st.file_uploader("Upload MP4 Video", type=["mp4", "mov", "avi"], key="video_uploader")
        sample_rate = st.slider("Sample Interval (seconds between frames)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
        max_vid_frames = st.number_input("Max Frames to Process", min_value=1, max_value=50, value=5)

    with vid_col2:
        st.markdown("**Video Evaluation Workflow:**")
        st.markdown("1. 🎞️ OpenCV extracts frames at the specified sample rate.")
        st.markdown("2. 🤖 VLM generates captions for each frame in sequence.")
        st.markdown("3. ✂️ Scene-cut detection checks for camera angle transitions.")
        st.markdown("4. 🛡️ Dual-Judge Evaluator verifies Spatial + Temporal consistency.")
        st.markdown("5. 🧠 ChromaDB only stores validated safe frames.")

    if st.button("▶️ Start Video Evaluation", use_container_width=True, key="btn_start_video"):
        if video_file:
            import tempfile
            import cv2
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(video_file.read())
            tfile.close()

            cap = cv2.VideoCapture(tfile.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_step = max(1, int(fps * sample_rate))

            progress_bar = st.progress(0, text="Extracting and evaluating frames...")
            frame_box = st.empty()
            gauge_box = st.empty()
            
            frame_idx = 0
            count = 0
            
            # Reset memory for fresh video session
            try:
                requests.post(f"{API_URL}/reset-memory", timeout=5)
            except:
                pass

            while cap.isOpened() and count < max_vid_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step == 0:
                    count += 1
                    fid = f"vid_frame_{count:03d}"
                    _, buffer = cv2.imencode('.jpg', frame)
                    img_b64 = base64.b64encode(buffer).decode('utf-8')

                    # Generate real VLM caption using Gemini Vision
                    with st.spinner(f"🤖 Generating VLM caption for {fid}..."):
                        try:
                            from app.services.video_evaluator import video_evaluator_service
                            vlm_caption = video_evaluator_service.generate_vlm_caption(img_b64)
                        except Exception:
                            vlm_caption = f"Video scene frame {count}"

                    with st.spinner(f"🛡️ Evaluating {fid}..."):
                        res = evaluate_frame(fid, vlm_caption, img_b64)

                    if "error" not in res:
                        st.session_state.history.append(res)
                        if res["status"] == "safe":
                            st.session_state.total_safe += 1
                        else:
                            st.session_state.total_hallucinated += 1

                        with frame_box.container():
                            st.image(frame, channels="BGR", caption=f"{fid} - Status: {res['status'].upper()}", width=400)
                        with gauge_box.container():
                            g_fig = create_dual_gauge(res["sfs_score"], res["tcs_score"], res["combined_score"])
                            st.plotly_chart(g_fig, use_container_width=True)

                    progress_bar.progress(count / max_vid_frames, text=f"Processed {count}/{max_vid_frames} frames")
                    time.sleep(0.3)

                frame_idx += 1

            cap.release()
            os.remove(tfile.name)
            st.success(f"Video evaluation completed! Processed {count} frames.")
            st.rerun()
        else:
            st.warning("⚠️ Please upload an MP4 video file to start evaluation.")

# ============================================================
# TAB 3: VECTOR MEMORY INSPECTOR
# ============================================================
with tab_memory:
    st.markdown("### 🧠 Live ChromaDB Sliding Window Context")
    st.caption("Inspect the active temporal memory buffer that supplies context to the Temporal Judge.")

    mem_col1, mem_col2 = st.columns([1, 3])
    with mem_col1:
        if st.button("🔄 Refresh Memory", use_container_width=True, key="btn_refresh_mem"):
            st.rerun()
        if st.button("🧹 Clear Memory Now", use_container_width=True, key="btn_clear_mem_tab"):
            try:
                requests.post(f"{API_URL}/reset-memory", timeout=5)
                st.success("Memory cleared!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    try:
        mem_res = requests.get(f"{API_URL}/memory", timeout=5).json()
        st.markdown(f"**Stored Frames Count:** `{mem_res.get('count', 0)}`")
        
        st.markdown("#### Current Context String (Sent to Groq LLM-as-a-Judge):")
        st.code(mem_res.get("context", "No context available."), language="text")

        frames = mem_res.get("frames", [])
        if frames:
            st.markdown("#### Chronological Frame History:")
            for f in frames:
                st.markdown(f"- **{f['frame_id']}**: {f['text']}")
        else:
            st.info("No frames currently in memory. Evaluated SAFE frames will appear here.")
    except Exception as e:
        st.warning(f"Could not connect to memory endpoint: {e}")

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

# --- Score Timeline Chart ---
if st.session_state.history:
    st.markdown("### 📊 Score Timeline (SFS / TCS / Combined)")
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
                <span style="color: {status_color}; font-weight: 600;">{item["status"].upper()}</span>
            </div>
            <div style="display: flex; gap: 1rem; margin-top: 0.5rem;">
                <span style="color: #f0883e; font-size: 0.85rem;">SFS: {item.get("sfs_score", "N/A")}</span>
                <span style="color: #bc8cff; font-size: 0.85rem;">TCS: {item.get("tcs_score", "N/A")}</span>
                <span style="color: #58a6ff; font-size: 0.85rem;">Combined: {item.get("combined_score", "N/A")}</span>
                <span style="color: #8b949e; font-size: 0.85rem;">{item.get("processing_time_ms", 0)}ms</span>
            </div>
            <p style="color: #8b949e; margin: 0.4rem 0 0 0; font-size: 0.8rem;">{item.get("spatial_reasoning", "")[:120]}...</p>
        </div>''', unsafe_allow_html=True)
else:
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: #8b949e;">
        <p style="font-size: 3rem;">🛡️</p>
        <p style="font-size: 1.2rem;">No evaluations yet. Upload an image + text above, or run the demo sequence from the sidebar.</p>
    </div>
    """, unsafe_allow_html=True)
            