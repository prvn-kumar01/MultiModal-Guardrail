# 🛡️ MultiModel-Guardrail: Real-Time Multimodal Guardrails & Evals

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev/)
[![Gemini Vision](https://img.shields.io/badge/Gemini-Vision_Spatial_Judge-4285F4.svg)](https://ai.google.dev/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Temporal_Judge-orange.svg)](https://groq.com/)
[![Docker](https://img.shields.io/badge/Docker-Unified_Container-2496ED.svg)](https://www.docker.com/)

> **Real-Time Dual-Judge Multimodal Guardrails & Temporal Hallucination Interceptor for Vision-Language Models (VLMs).**

MultiModel-Guardrail is a production-ready, API-driven Guardrail Microservice and Full-Stack Web Platform that sits between your Vision-Language Model (VLM) and downstream safety-critical applications. It runs a **Dual-Judge System** in parallel — a **Spatial Judge** (Gemini Vision) verifies captions match actual image pixels, while a **Temporal Judge** (Groq LLM) checks physical and temporal consistency against a **ChromaDB sliding window** of verified past frames.

Live Demo: [`multimodal-guardrail-1.onrender.com`](https://multimodal-guardrail-1.onrender.com)

---

## 🏗️ Architecture

![MultiModel-Guardrail Architecture](assets/architecture.jpg)

**Dual-Judge Verification & Anti-Memory-Poisoning Flow:**
1. **Frame Ingestion** → Single image upload, uploaded MP4/WebM video stream, or live webcam feed.
2. **FastAPI `/evaluate`** → Sanitizes/validates payload and retrieves chronological + semantic context from ChromaDB.
3. **Parallel Dual-Judge Execution (`asyncio.gather`)**:
   - 🔍 **Spatial Judge (Gemini Vision)** → Verifies objects, colors, actions, and positions against actual pixels → **SFS Score**
   - ⏱️ **Temporal Judge (Groq LPU LLM)** → Verifies physical continuity against the last `N` safe frames → **TCS Score**
4. **Hard Veto Gate** → If `SFS < veto_threshold` (default `0.50`), frame is **unconditionally rejected** regardless of high temporal score.
5. **Combined Scoring** → `Combined = (w_s × SFS) + (w_t × TCS)` compared against policy threshold (default `0.70`).
6. **Conditional Storage (Anti-Memory-Poisoning)** → Only `SAFE` frames are committed to ChromaDB; `HALLUCINATED` frames are intercepted, logged in the persistent audit trail, and dropped from vector memory.

---

## ✨ Key Capabilities

- **Dual-Judge Verification UI (React 19 + Tailwind CSS v4):**
  - **Single Frame Evaluator:** Upload images or test preset fixtures, auto-caption with Gemini, and inspect SFS/TCS/Combined SVG gauges, confidence level, formula breakdown, and Hard Veto Gate alerts.
  - **Video Stream Evaluator:** Sequential frame sampler for uploaded MP4/WebM videos or live webcam streams with live telemetry & frame timeline ticker.
  - **Temporal Memory Inspector (ChromaDB):** Live sliding-window buffer inspector showing exact prompt context injected into the Temporal Judge.
  - **Automated Benchmark Suite:** Runs both **Spatial Faithfulness** tests and a **5-frame Sequential Temporal Anti-Poisoning Suite** with expandable judge reasoning and JSON report export.
  - **Policy Tuner, Persistent Audit Log & API Console:** Switch between domain presets (*Balanced*, *Strict Autonomous*, *Medical / Clinical*, *Permissive*), inspect persisted evaluation logs (CSV export), and copy cURL/Python integration snippets.
- **Lightweight Cloud-Native Footprint (<150MB RAM):**
  - Uses Google Gemini `gemini-embedding-001` (`768`-dim) cloud embeddings (with deterministic MD5 offline fallback) and automatic Vision model fallback (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-flash-lite-latest` → `gemini-3-flash-preview`) instead of heavyweight local PyTorch/HuggingFace weights, running cleanly inside Render's 512MB Free Tier container.

---

## 🚀 Quick Start (Local Development)

### Prerequisites
- Python 3.10+ & Node.js 20+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- [Groq API Key](https://console.groq.com/) (free)
- [Google Gemini API Key](https://aistudio.google.com/) (free)

### 1. Clone & Install Backend
```bash
git clone https://github.com/prvn-kumar01/MultiModel-Guardrail.git
cd MultiModel-Guardrail

# Create virtual environment
uv venv .venv
# Windows PowerShell: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

uv pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your keys:
```env
GROQ_API_KEY="gsk_your_groq_api_key_here"
GEMINI_API_KEY="your_gemini_api_key_here"
LANGCHAIN_TRACING_V2="false"
CHROMA_PERSIST_DIR="./chroma_db"
MAX_WINDOW_SIZE="5"
GEMINI_VISION_MODEL="gemini-3.5-flash-lite"
GROQ_TEXT_MODEL="openai/gpt-oss-120b"
SPATIAL_WEIGHT="0.4"
TEMPORAL_WEIGHT="0.6"
COMBINED_THRESHOLD="0.7"
VETO_THRESHOLD="0.5"
```

### 3. Start Backend + React Frontend
```bash
# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — React 19 dashboard
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (or `http://127.0.0.1:8000/docs` for Swagger API docs).

---

## 🐳 Unified Docker & Render Deployment

The root `Dockerfile` builds the React 19 SPA (`Stage 1: node:20-alpine`) and bundles it directly inside the Python FastAPI server (`Stage 2: python:3.10-slim`) as a single unified web service:

```bash
docker-compose up -d --build
```
Access the full-stack app at `http://localhost:8000`.

To deploy on Render, connect your GitHub repo using `render.yaml` (`runtime: docker`, `plan: free`) and set `GROQ_API_KEY` and `GEMINI_API_KEY` in Render Environment Variables.

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health, active judge models, policy, and summary stats |
| `POST` | `/evaluate` | Runs Dual-Judge verification (`SFS`, `TCS`, `combined_score`, `veto_triggered`, `confidence`) |
| `POST` | `/api/caption` | Generates a VLM caption for a frame using Gemini Vision |
| `GET` | `/memory` | Inspects active ChromaDB sliding window frames & prompt context |
| `POST` | `/reset-memory` | Clears ChromaDB sliding window memory |
| `GET` | `/api/stats` | Persistent evaluation metrics, rejection rate, average latency |
| `GET` / `DELETE` | `/api/history` | Persistent evaluation audit log (newest first) |
| `GET` / `PUT` | `/api/policy` | Read/update live scoring weights, thresholds, or domain presets |
| `GET` | `/api/fixtures` | Curated spatial test fixtures (`tests/fixtures/`) |
| `GET` | `/api/temporal-benchmark` | 5-frame temporal consistency & anti-poisoning sequence |

---

## 🔌 Using MultiModel-Guardrail as a Microservice & VLM Middleware

MultiModel-Guardrail is **VLM-agnostic**: you can deploy it once as an independent verification **microservice** and wire it as an **output firewall middleware** right after *any* Vision-Language Model (`GPT-4o`, `Claude`, `Gemini`, `LLaVA`, `Qwen-VL`) before captions reach users, actuators, or databases.

```text
[Image / Video Frame]
        │
        ├──► [1. Your VLM] ──► Candidate Caption ("A purple dragon...")
        │                               │
        ▼                               ▼
[Image + Caption] ──► [2. MultiModel-Guardrail Microservice: POST /evaluate]
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
          status == "safe"                          status == "hallucinated"
                 │                                             │
                 ▼                                             ▼
    Deliver Output + Commit Memory        1) Self-Correct Retry Loop (with judge reasoning)
                                          2) Deterministic Safe Fallback (on Hard Veto)
                                          3) Log to Persistent Audit Trail (/api/history)
```

---

### Option A: Run as a Standalone Microservice

Deploy the microservice via Docker, Render, or Uvicorn and manage its lifecycle over REST:

```bash
# Run containerized microservice on port 8000 (Swagger docs at /docs)
docker-compose up -d --build
```

Standard microservice lifecycle calls from any orchestrator / backend:
1. **Health & Readiness Check:** `GET /health` → verifies active judge models, memory window size, and live stats.
2. **Set Domain Safety Policy:** `PUT /api/policy` → configure `strict_autonomous`, `medical_clinical`, `balanced`, or custom weights/thresholds at runtime.
3. **Initialize Stream Session:** `POST /reset-memory` → resets the ChromaDB sliding window whenever a new video/camera stream begins.
4. **Evaluate Every Frame:** `POST /evaluate` → returns `safe` or `hallucinated` with `sfs_score`, `tcs_score`, `combined_score`, `veto_triggered`, `confidence`, and dual-judge reasoning.
5. **Monitor & Audit:** `GET /api/stats` and `GET /api/history` → track rejection rates, average latency, and blocked hallucinations.

#### Example: Configuring Strict Autonomous Policy on Startup
```bash
curl -X PUT "https://multimodal-guardrail-1.onrender.com/api/policy" \
  -H "Content-Type: application/json" \
  -d '{
    "preset_name": "strict_autonomous",
    "spatial_weight": 0.5,
    "temporal_weight": 0.5,
    "combined_threshold": 0.85,
    "veto_threshold": 0.65
  }'
```

---

### Option B: Integrate as a VLM Middleware (Python)

Wrap your existing VLM inference function so every generated caption must pass the guardrail before downstream use—including automatic **Self-Correction Retry** using the judge's reasoning:

```python
import base64
import requests

GUARDRAIL_URL = "https://multimodal-guardrail-1.onrender.com"  # or http://127.0.0.1:8000

def run_your_vlm(image_bytes: bytes, correction_hint: str = "") -> str:
    """Replace with your actual VLM call (LLaVA, Qwen-VL, GPT-4o, Gemini, etc.)."""
    return "A red car is stopped at a traffic light."

def verified_vlm_predict(frame_id: str, image_bytes: bytes, max_retries: int = 1) -> dict:
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    hint = ""

    for _ in range(max_retries + 1):
        # 1. Generate caption from your upstream VLM
        vlm_text = run_your_vlm(image_bytes, correction_hint=hint)

        # 2. Intercept & verify through MultiModel-Guardrail
        verdict = requests.post(
            f"{GUARDRAIL_URL}/evaluate",
            json={"frame_id": frame_id, "image_base64": image_b64, "vlm_text": vlm_text},
            timeout=30,
        ).json()

        # 3. Allow output if verified SAFE
        if verdict["status"] == "safe":
            return {"allowed": True, "caption": vlm_text, "guardrail": verdict}

        # 4. Self-Correction Retry: pass judge reasoning back to VLM
        hint = (
            f"Previous caption failed guardrail. "
            f"Spatial note: {verdict['spatial_reasoning']} | "
            f"Temporal note: {verdict['temporal_reasoning']}. Inspect the image again carefully."
        )

    # 5. Deterministic Safe Fallback if retries still hallucinate or Hard Veto triggers
    return {
        "allowed": False,
        "caption": "[BLOCKED BY GUARDRAIL] Unsafe/ungrounded visual output intercepted.",
        "guardrail": verdict,
    }
```

---

### Option C: Integrate as a Middleware in JavaScript / Node.js

```javascript
export async function guardrailMiddleware(frameId, imageBase64OrDataUri, vlmCaption) {
  const res = await fetch("https://multimodal-guardrail-1.onrender.com/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      frame_id: frameId,
      image_base64: imageBase64OrDataUri, // raw base64 or data:image/...;base64,... both supported
      vlm_text: vlmCaption,
    }),
  });

  if (!res.ok) throw new Error(`Guardrail API error: ${res.status}`);
  const verdict = await res.json();

  if (verdict.status === "hallucinated" || verdict.veto_triggered) {
    return { allowed: false, verdict };
  }
  return { allowed: true, caption: vlmCaption, verdict };
}
```

### Direct cURL Call & Sample Response
```bash
curl -X POST "https://multimodal-guardrail-1.onrender.com/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
    "frame_id": "cam01_frame_0042",
    "image_base64": "<BASE64_OR_DATA_URI_JPEG>",
    "vlm_text": "A red car is stopped at a traffic light."
  }'
```

```json
{
  "frame_id": "cam01_frame_0042",
  "status": "safe",
  "sfs_score": 0.95,
  "tcs_score": 0.95,
  "combined_score": 0.95,
  "spatial_reasoning": "[ACCURATE] Red car at traffic intersection is clearly visible.",
  "temporal_reasoning": "[CONSISTENT] Follows previous street driving frames.",
  "processing_time_ms": 620,
  "veto_triggered": false,
  "confidence": "high",
  "threshold_used": 0.7,
  "judge_warning": null
}
```

> **Production Note:** v2.0 maintains a single active ChromaDB sliding-window stream (call `POST /reset-memory` when switching streams). For multi-tenant concurrent cameras, add `session_id` namespacing and `X-API-Key` middleware in future iterations (see [docs/FUTURE_SCOPE_AND_EVAL_METHODS.md](docs/FUTURE_SCOPE_AND_EVAL_METHODS.md)).

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Frontend | React 19, Vite, Tailwind CSS v4, Lucide Icons | Interactive real-time dashboard & video/webcam capture |
| Backend | FastAPI, Uvicorn, Pydantic v2 | Async REST API & static SPA hosting |
| Spatial Judge | Google Gemini Vision | Pixel-to-text spatial faithfulness verification |
| Temporal Judge | Groq LPU + LangChain Groq | High-speed temporal consistency reasoning |
| Vector Memory | ChromaDB + Gemini `gemini-embedding-001` | Sliding window + semantic memory with <150MB RAM footprint |
| Audit & Policy | JSON-backed AuditStore | Runtime domain profiles & persistent evaluation history |
| Deployment | Multi-stage Docker & Render | Single-container cloud deployment |

---

## 📁 Project Structure

```
MultiModel-Guardrail/
├── Dockerfile                # Unified Node build + Python FastAPI runner
├── docker-compose.yml        # Local Docker orchestration
├── render.yaml               # Render.com Blueprint (Free Tier ready)
├── requirements.txt          # Cloud-optimized lightweight Python dependencies
├── LICENSE                   # MIT License
├── .env.example              # Environment variable template
├── docs/
│   ├── PROJECT_REPORT.md                  # Formal academic/engineering project report & architectures
│   ├── COMPLETE_STUDY_GUIDE.md            # Deep-dive walkthrough & viva Q&A guide
│   └── FUTURE_SCOPE_AND_EVAL_METHODS.md   # Presentation architecture, evals & v3.0 roadmap
├── app/
│   ├── main.py               # FastAPI routes, API endpoints & SPA static serving
│   ├── schemas.py            # Validated Pydantic models (Request/Response/Policy)
│   ├── core/config.py        # Settings & threshold configuration
│   ├── services/
│   │   ├── evaluator.py      # Parallel Dual-Judge engine + Hard Veto Gate
│   │   ├── memory.py         # ChromaDB sliding window + Gemini cloud embeddings
│   │   ├── audit.py          # Persistent audit trail & runtime policy presets
│   │   └── video_evaluator.py# OpenCV video frame & scene-cut processor
│   └── utils/logger.py       # Structured logger
├── frontend/                 # React 19 + Vite + Tailwind v4 SPA
│   └── src/
│       ├── App.jsx
│       ├── services/api.js
│       └── components/       # SingleFrameTab, VideoEvaluatorTab, MemoryInspectorTab, BenchmarkTab, AuditPolicyTab, ScoreGauge
└── tests/
    ├── fixtures/             # Real road/traffic/parking images + demo_traffic_stream.webm video
    ├── test_dataset.py       # Curated spatial & temporal benchmark definitions
    ├── test_unit.py          # Pytest unit tests (veto gate, mappings, schemas)
    ├── test_api_unit.py      # Zero-dependency unittest API & logic test suite
    ├── test_pipeline.py      # Live 3-frame API smoke test
    └── test_multimodal.py    # Live accuracy evaluation script
```

---

## 🧪 Running Tests

```bash
# Offline unit & FastAPI endpoint tests (no API keys or running server required)
python -m unittest tests/test_api_unit.py -v

# Or with pytest
pytest tests/ -v

# Live integration tests (requires running backend on port 8000 + valid API keys)
python tests/test_pipeline.py
python tests/test_multimodal.py
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
