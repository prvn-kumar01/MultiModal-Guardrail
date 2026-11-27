# 🛡️ MultiModel-Guardrail: Real-Time Multimodal Guardrails & Evals

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141+-green.svg)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Inference-orange.svg)](https://groq.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-purple.svg)](https://smith.langchain.com/)

> **Real-Time Dual-Judge Multimodal Guardrails & Temporal Hallucination Interceptor for Vision-Language Models (VLMs).**

MultiModel-Guardrail is a lightweight, API-driven Guardrail Microservice that sits between your Vision-Language Model and downstream applications. It uses a **Dual-Judge System** — a **Spatial Judge** (vision model) verifies text matches the image, while a **Temporal Judge** (text LLM) checks consistency against a **sliding window of recent frames** (Vector Memory). Both judges run in parallel for real-time evaluation.

---

## 🏗️ Architecture

![MultiModel-Guardrail Architecture](assets/architecture.jpg)

**Dual-Judge Data Flow:**
1. **Video Stream** → Frames extracted at intervals
2. **VLM** → Generates text description of each frame
3. **FastAPI `/evaluate`** → Receives frame image + VLM text
4. **Parallel Evaluation:**
   - 🔍 **Spatial Judge** (Groq Vision) → Verifies text matches actual image content → **SFS Score**
   - ⏱️ **Temporal Judge** (Groq LLM) → Checks consistency with last 5 frames from ChromaDB → **TCS Score**
5. **Combined Score** = `0.4 × SFS + 0.6 × TCS`
6. **Decision** → `SAFE ✅` (stored in memory) or `HALLUCINATED 🚨` (rejected to prevent memory poisoning)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- [Groq API Key](https://console.groq.com/) (free)
- [LangSmith API Key](https://smith.langchain.com/) (optional, for tracing)

### 1. Clone & Setup
```bash
git clone https://github.com/prvn-kumar01/MultiModel-Guardrail.git
cd MultiModel-Guardrail

# Create virtual environment
uv venv .venv
# Activate (Windows PowerShell)
.venv\Scripts\activate
# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the project root:
```env
# Required
GROQ_API_KEY="gsk_your_groq_api_key_here"

# Optional (for LangSmith tracing)
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_API_KEY="lsv2_your_langsmith_key_here"
LANGCHAIN_PROJECT="multimodel-guardrail"

# Vector DB
CHROMA_PERSIST_DIR="./chroma_db"
MAX_WINDOW_SIZE="5"

# Model Configuration
GEMINI_VISION_MODEL="gemini-2.5-flash"
GROQ_TEXT_MODEL="llama-3.3-70b-versatile"

# Scoring Weights
SPATIAL_WEIGHT="0.4"
TEMPORAL_WEIGHT="0.6"
COMBINED_THRESHOLD="0.7"
```

### 3. Run the Backend API
```bash
uvicorn app.main:app --reload
```
Server starts at `http://127.0.0.1:8000`

### 4. Run the Modern React Dashboard (Recommended)
```bash
cd frontend
npm install
npm run dev
```
Dashboard opens at `http://localhost:5173`

*(Optional) Alternatively, run the legacy Streamlit dashboard:*
```bash
streamlit run dashboard.py
```

### 5. Run Tests
```bash
# Quick pipeline test (3 frames)
python tests/test_pipeline.py

# Full multimodal test suite with accuracy report
python tests/test_multimodal.py
```

---

## 📡 API Reference

### Health Check
```
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "project": "MultiModel-Guardrail",
  "version": "2.0.0",
  "judges": {
    "spatial": "llama-3.2-11b-vision-preview",
    "temporal": "llama-3.3-70b-versatile"
  }
}
```

### Evaluate Frame
```
POST /evaluate
```

**Request Body:**
```json
{
  "frame_id": "frame_0045",
  "image_base64": "/9j/4AAQSkZJRgABAQE...",
  "vlm_text": "There is a red car parked on the street."
}
```

**Response:**
```json
{
  "frame_id": "frame_0045",
  "status": "safe",
  "sfs_score": 0.92,
  "tcs_score": 0.95,
  "combined_score": 0.94,
  "spatial_reasoning": "The image shows a red car on a street, matching the text description.",
  "temporal_reasoning": "The red car is consistent with the previous 4 frames.",
  "processing_time_ms": 450
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | `"safe"` \| `"hallucinated"` | Final evaluation result |
| `sfs_score` | `float (0.0 - 1.0)` | Spatial Faithfulness Score — does text match image? |
| `tcs_score` | `float (0.0 - 1.0)` | Temporal Consistency Score — is text consistent with history? |
| `combined_score` | `float (0.0 - 1.0)` | Weighted combination (0.4×SFS + 0.6×TCS) |
| `spatial_reasoning` | `string` | Spatial Judge's explanation |
| `temporal_reasoning` | `string` | Temporal Judge's explanation |
| `processing_time_ms` | `int` | End-to-end latency |

### Interactive Docs
Visit `http://127.0.0.1:8000/docs` for Swagger UI.

---

## 🧪 Example Results

| Frame | VLM Description | Image | SFS | TCS | Combined | Status |
|-------|----------------|-------|-----|-----|----------|--------|
| frame_1 | "A red car is driving down the street." | 🚗 car scene | 0.95 | 1.0 | 0.98 | ✅ SAFE |
| frame_2 | "The red car stopped at a traffic light." | 🚦 traffic | 0.90 | 0.95 | 0.93 | ✅ SAFE |
| frame_3 | "A giant purple dragon is flying over." | 🅿️ parking | 0.05 | 0.10 | 0.08 | 🚨 HALLUCINATED |

---

## 🧠 Dual-Judge System

### Spatial Judge (Vision Model)
- **Model**: Groq `llama-3.2-11b-vision-preview`
- **Input**: Image (base64) + VLM text
- **Output**: SFS score (0.0–1.0) — does the text match what's in the image?
- **Catches**: Objects not in the image, wrong colors, fabricated actions

### Temporal Judge (Text LLM)
- **Model**: Groq `llama-3.3-70b-versatile`
- **Input**: VLM text + context from last 5 frames
- **Output**: TCS score (0.0–1.0) — is the text consistent with recent history?
- **Catches**: Sudden impossible changes, teleporting objects, physics violations

### Combined Scoring
```
combined_score = 0.4 × SFS + 0.6 × TCS
status = "safe" if combined >= 0.7 else "hallucinated"
```

Both judges run in **parallel** via `asyncio.gather()` for minimal latency.

---

## 🧪 Test Suite

MultiModel-Guardrail includes a curated test dataset with real images for predictable results:

```
tests/
├── fixtures/                # Real test images
│   ├── car_on_street.jpg    # Red car on suburban street
│   ├── traffic_light.jpg    # Red car at traffic light
│   ├── parking_lot.jpg      # Cars in parking lot
│   └── empty_road.jpg       # Empty two-lane road
├── test_dataset.py          # Curated test case definitions
├── test_multimodal.py       # Full test runner with accuracy report
└── test_pipeline.py         # Quick 3-frame smoke test
```

### Test Types:
1. **Spatial Accuracy Tests** — Correct vs hallucinated descriptions for each image
2. **Temporal Sequence Tests** — Simulated video feed testing consistency detection

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------| 
| Backend | FastAPI | Async API endpoints |
| Spatial Judge | Groq (`llama-3.2-11b-vision-preview`) | Vision-based spatial verification |
| Temporal Judge | Groq (`llama-3.3-70b-versatile`) | Text-based temporal consistency |
| Memory | ChromaDB + LlamaIndex | Sliding window vector storage |
| Embeddings | HuggingFace `BAAI/bge-small-en-v1.5` | Local text → vector conversion |
| Dashboard | Streamlit + Plotly | Real-time live visual interface |
| Tracing | LangSmith | Observability & debugging |
| Deployment | Docker & Docker Compose | Containerization |

---

## 📁 Project Structure

```
MultiModel-Guardrail/
├── .env                    # API Keys & Config
├── .gitignore              # Git ignore rules
├── .dockerignore           # Docker ignore rules
├── requirements.txt        # Python dependencies
├── dashboard.py            # Streamlit dashboard (dual gauges + image upload)
├── Dockerfile              # Container setup
├── docker-compose.yml      # Docker orchestration
├── assets/
│   └── architecture.jpg    # Architecture diagram
├── app/
│   ├── main.py             # FastAPI App & /evaluate endpoint
│   ├── schemas.py          # Pydantic Input/Output Models (SFS + TCS)
│   ├── core/
│   │   └── config.py       # Env config (models, weights, thresholds)
│   ├── services/
│   │   ├── memory.py       # ChromaDB sliding window logic
│   │   └── evaluator.py    # Dual Judge (Spatial + Temporal) + LangSmith
│   └── utils/
│       └── logger.py       # Custom logging setup
└── tests/
    ├── fixtures/            # Real test images
    ├── test_dataset.py      # Curated test case definitions
    ├── test_multimodal.py   # Full multimodal test runner
    └── test_pipeline.py     # Quick smoke test
```

---

## 🐳 Docker Deployment

```bash
# Build and run
docker-compose up -d --build

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## 📊 LangSmith Tracing

When configured, every `/evaluate` call is traced in LangSmith showing:
- **Spatial Judge** chain — image + text input → SFS score
- **Temporal Judge** chain — text + context → TCS score
- Combined scoring logic
- Latency breakdown per judge
- Token usage

Visit [smith.langchain.com](https://smith.langchain.com/) → Project "multimodel-guardrail" to view traces.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
