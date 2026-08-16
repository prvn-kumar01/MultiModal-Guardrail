# 🛡️ TemporalShield: Real-Time Multimodal Guardrails & Evals

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141+-green.svg)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Inference-orange.svg)](https://groq.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-purple.svg)](https://smith.langchain.com/)

> **Real-Time Sliding-Window Guardrails & Temporal Hallucination Interceptor for Vision-Language Models (VLMs).**

TemporalShield is a lightweight, API-driven Guardrail Microservice that sits between your Vision-Language Model and downstream applications. It intercepts VLM outputs, compares them against a **sliding window of recent frames** (Vector Memory), and uses a **fast LLM-as-a-Judge** to evaluate spatial faithfulness and temporal consistency in real-time.

---

## 🏗️ Architecture

![TemporalShield Architecture](assets/architecture.jpg)

**Data Flow:**
1. **Video Stream** → Frames extracted at intervals
2. **VLM** → Generates text description of each frame
3. **FastAPI `/evaluate`** → Receives frame + VLM text
4. **ChromaDB Memory** → Retrieves context from last 5 frames
5. **Groq LLM Judge** → Scores temporal consistency (TCS)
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
git clone https://github.com/your-username/temporalshield.git
cd temporalshield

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
LANGCHAIN_PROJECT="temporalshield"

# Vector DB
CHROMA_PERSIST_DIR="./chroma_db"
MAX_WINDOW_SIZE="5"
```

### 3. Run the Server
```bash
uvicorn app.main:app --reload
```
Server starts at `http://127.0.0.1:8000`

### 4. Run the Dashboard (Streamlit)
```bash
streamlit run dashboard.py
```
Dashboard opens at `http://localhost:8501`

### 5. Test the Pipeline
```bash
python tests/test_pipeline.py
```

---

## 📡 API Reference

### Health Check
```
GET /health
```
**Response:** `{"status": "healthy", "project": "TemporalShield"}`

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
  "tcs_score": 0.95,
  "reasoning": "The red car is consistent with the previous 4 frames.",
  "processing_time_ms": 120
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | `"safe"` \| `"hallucinated"` | Evaluation result |
| `tcs_score` | `float (0.0 - 1.0)` | Temporal Consistency Score |
| `reasoning` | `string` | Judge's explanation |
| `processing_time_ms` | `int` | End-to-end latency |

### Interactive Docs
Visit `http://127.0.0.1:8000/docs` for Swagger UI.

---

## 🧪 Example Results

| Frame | VLM Description | Status | TCS |
|-------|----------------|--------|-----|
| frame_1 | "A red car is driving down the street." | ✅ SAFE | 1.0 |
| frame_2 | "The red car is approaching a traffic light." | ✅ SAFE | 1.0 |
| frame_3 | "A giant purple dragon is flying over the red car." | 🚨 HALLUCINATED | 0.0 |

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend | FastAPI | Async API endpoints |
| Memory | ChromaDB + LlamaIndex | Sliding window vector storage |
| Embeddings | HuggingFace `BAAI/bge-small-en-v1.5` | Local text → vector conversion |
| Judge | Groq (`llama-3.3-70b-versatile`) | Ultra-fast LLM evaluation |
| Dashboard | Streamlit + Plotly | Real-time live visual interface |
| Tracing | LangSmith | Observability & debugging |
| Deployment | Docker & Docker Compose | Containerization |

---

## 📁 Project Structure

```
temporalshield/
├── .env                    # API Keys (Groq, LangSmith)
├── .gitignore              # Git ignore rules
├── .dockerignore           # Docker ignore rules
├── requirements.txt        # Python dependencies
├── dashboard.py            # Streamlit live visual dashboard
├── Dockerfile              # Container setup
├── docker-compose.yml      # Docker orchestration
├── assets/
│   └── architecture.jpg    # Architecture diagram
├── app/
│   ├── main.py             # FastAPI App & /evaluate endpoint
│   ├── schemas.py          # Pydantic Input/Output Models
│   ├── core/
│   │   └── config.py       # Environment variable loader
│   ├── services/
│   │   ├── memory.py       # ChromaDB sliding window logic
│   │   └── evaluator.py    # Groq LLM Judge + LangSmith tracing
│   └── utils/
│       └── logger.py       # Custom logging setup
└── tests/
    └── test_pipeline.py    # E2E test script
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
- Input prompt with context
- Groq model response
- Latency breakdown
- Token usage

Visit [smith.langchain.com](https://smith.langchain.com/) → Project "temporalshield" to view traces.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
