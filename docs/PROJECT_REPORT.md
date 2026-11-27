# MultiModel-Guardrail: Real-Time Dual-Judge Multimodal Guardrail & Temporal Hallucination Interceptor

**Comprehensive Technical Project Report**  
**Version:** 2.0.0  
**Repository:** `MultiModel-Guardrail`  
**Live Deployment:** `https://multimodal-guardrail-1.onrender.com`  
**License:** MIT License  

---

## Abstract

Vision-Language Models (VLMs) are increasingly deployed in safety-critical multimodal applications such as autonomous driving perception, clinical imaging assistance, robotics, and video surveillance. Despite rapid progress, modern VLMs frequently suffer from **spatial hallucinations** (describing objects, colors, or actions absent from an image) and **temporal hallucinations** (generating captions across video frames that violate physical continuity or short-term scene history). Furthermore, naively feeding unverified VLM outputs back into conversational or vector memory causes **temporal memory poisoning**, where a single hallucination corrupts subsequent frame evaluations.

This project presents **MultiModel-Guardrail (v2.0)**, an API-driven, VLM-agnostic guardrail microservice and full-stack evaluation platform. The system intercepts candidate VLM captions and executes two specialized judges concurrently via Python `asyncio.gather()`: a **Spatial Faithfulness Judge** powered by Google Gemini Vision (computing the Spatial Faithfulness Score, **SFS**) and a **Temporal Consistency Judge** powered by Groq LPU LLM inference (computing the Temporal Consistency Score, **TCS**) against a persistent **ChromaDB** sliding-window and semantic memory buffer. Judges output discrete rubric categories mapped deterministically to fixed numeric scores. A **Hard Spatial Veto Gate** unconditionally blocks captions exhibiting severe spatial mismatch (`SFS < veto_threshold`), preventing high temporal continuity from masking fabricated visual claims. Only verified `safe` frames are committed to ChromaDB, eliminating memory poisoning, while all verdicts are persisted in a thread-safe JSON-backed audit store supporting runtime domain safety policies (*Balanced*, *Strict Autonomous*, *Medical / Clinical*, *Permissive*).

Engineered for cloud portability under strict memory constraints, local PyTorch/HuggingFace embeddings (~700MB–800MB+ RAM) were replaced with Google Gemini `text-embedding-004` cloud embeddings and a deterministic 768-dimensional MD5 hash fallback, keeping memory usage under 150MB RAM and enabling single-container deployment (React 19 SPA bundled inside FastAPI via multi-stage Docker) on Render's 512MB Free Tier.

---

## Chapter 1: Introduction

### 1.1 Background and Motivation
Vision-Language Models bridge computer vision and natural language generation by conditioning autoregressive text decoders on visual embeddings. In real-world deployments, downstream control loops, human operators, or downstream LLM agents consume generated visual captions as structured perception facts. However, autoregressive language priors often overpower visual grounding, causing models to hallucinate plausible-sounding but non-existent objects or events.

In continuous video streams, a second failure mode emerges: stateless frame-by-frame inference lacks short-term episodic context. Consequently, VLM descriptions can drift or contradict physically established facts from seconds earlier (e.g., an object teleporting or vanishing instantaneously). Existing guardrails typically evaluate text-only policies or rely on single-frame verification, leaving multimodal systems vulnerable to temporal inconsistency and self-reinforcing memory corruption.

### 1.2 Problem Statement
To deploy VLMs reliably in real-world pipelines, a guardrail layer must address four engineering problems simultaneously:
1. **Dual-Axis Hallucination Detection:** Verify both *pixel-to-text spatial grounding* and *frame-to-frame temporal continuity* without doubling inference latency.
2. **Score Determinism & Veto Safety:** Prevent noisy LLM floating-point scoring variance and prevent strong temporal history from overriding blatant visual fabrication.
3. **Anti-Memory-Poisoning:** Maintain short-term episodic memory across video sequences while strictly preventing rejected hallucinations from contaminating future context.
4. **Zero-GPU Cloud Deployability & Plug-and-Play Integration:** Provide a lightweight, VLM-agnostic REST interface and visual operations dashboard capable of running within a 512MB RAM cloud container.

### 1.3 Objectives
- Design and implement a parallel **Dual-Judge** evaluation engine using FastAPI and `asyncio`.
- Build a hybrid chronological + semantic **Temporal Memory** subsystem in ChromaDB with FIFO sliding-window eviction and restart-safe ordering.
- Implement a **Hard Spatial Veto Gate**, deterministic rubric mapping, confidence margin calculation, and live configurable domain safety presets.
- Develop a modern **React 19** full-stack operations console covering single-frame evaluation, sequential video/webcam stream inspection, ChromaDB memory inspection, automated spatial + temporal benchmarking, and policy/audit management.
- Containerize the full stack into a single unified multi-stage Docker image compatible with Render Free Tier limits (<512MB RAM).

### 1.4 System Scope
`MultiModel-Guardrail` acts as a model-agnostic output verification firewall. It does not replace the upstream perception VLM; instead, any upstream model (`GPT-4o`, `Gemini`, `Claude`, `LLaVA`, `Qwen-VL`) submits its generated image-caption pair to `POST /evaluate` prior to downstream execution.

---

## Chapter 2: Methodology & Engineering Trade-Offs

### 2.1 Dual-Judge Separation vs. Monolithic Prompting
Combining spatial pixel verification and long multi-frame consistency checking into a single prompt overloads one vision model and prevents hardware specialization. Splitting evaluation into:
- **Spatial Judge (Multimodal Vision Model):** Focuses strictly on visual grounding (objects, colors, spatial positions, actions).
- **Temporal Judge (High-Speed Text LLM on Groq LPU):** Focuses strictly on physical plausibility and narrative continuity against recent verified context.

Because both tasks execute concurrently via `asyncio.gather()`, total evaluation latency approaches `max(T_spatial, T_temporal)` rather than `T_spatial + T_temporal`.

### 2.2 Discrete Rubric Categorization vs. Continuous Score Generation
Large Language Models exhibit poor numerical calibration when prompted directly for continuous scores (e.g., returning arbitrary numbers like `0.73` vs `0.81`). Instead, `MultiModel-Guardrail` instructs each judge to output one of four strictly defined categorical labels alongside concise textual reasoning, which Python maps deterministically to fixed floating-point scores.

### 2.3 Cloud Embeddings vs. Local Transformer Models
Early prototypes used `LlamaIndex` with local HuggingFace `BAAI/bge-small-en-v1.5` embeddings (`torch` + `sentence-transformers`), consuming ~700MB–800MB+ RAM and causing Out-of-Memory (OOM) crashes on Render's 512MB Free Tier. Replacing local weights with Gemini `text-embedding-004` API embeddings (plus a 768-dim MD5 deterministic hash fallback for offline resilience) eliminated local model RAM overhead while keeping vector dimensions aligned.

---

## Chapter 3: System Architectures

This chapter presents five complementary architectural views covering middleware integration, internal evaluation flow, request execution sequence, video streaming ingestion, and unified cloud deployment.

### 3.1 High-Level Middleware & VLM Firewall Architecture

`MultiModel-Guardrail` sits downstream of any perception VLM as an independent HTTP microservice boundary.

```mermaid
flowchart LR
    SRC["Camera / Image / Video Frame"] --> VLM["Upstream VLM - GPT-4o, LLaVA, Qwen-VL, Gemini"]
    SRC --> GW["MultiModel-Guardrail API - POST /evaluate"]
    VLM -->|"Candidate VLM Caption"| GW
    GW -->|"status = safe"| APP["Downstream App - Robotics, Car, Dashboard"]
    GW -->|"status = hallucinated"| ACT1["Action 1: Safe Fallback Block"]
    GW -->|"status = hallucinated"| ACT2["Action 2: Self-Correction Retry Loop to VLM"]
    GW -->|"status = hallucinated"| ACT3["Action 3: Audit Alert and Human Review"]
```

### 3.2 Dual-Judge Evaluation & Anti-Memory-Poisoning Architecture

Inside the backend (`app/main.py`, `app/services/evaluator.py`, `app/services/memory.py`, `app/services/audit.py`), every evaluation traverses validation, hybrid context lookup, concurrent dual judging, veto gating, and conditional memory storage.

```mermaid
flowchart TD
    REQ["Incoming Request: frame_id, image_base64, vlm_text"] --> VAL["Pydantic Schema Validator - schemas.py"]
    VAL -->|"Strip data:URI prefix and enforce 10MB limit"| CTX["TemporalMemory.get_recent_context - memory.py"]
    CTX -->|"Chronological Window max 5 + Top 3 Semantic Hits"| PAR["Parallel Orchestrator - asyncio.gather"]

    PAR --> SP["Spatial Judge - Gemini Vision"]
    PAR --> TP["Temporal Judge - Groq LPU LLM"]

    SP -->|"ACCURATE / MOSTLY / INACCURATE / FABRICATED"| SMAP["SPATIAL_SCORE_MAP -> SFS 0.10 to 0.95"]
    TP -->|"CONSISTENT / MINOR_DEV / INCONSISTENT / IMPOSSIBLE"| TMAP["TEMPORAL_SCORE_MAP -> TCS 0.10 to 0.95"]

    SMAP --> VETO{"Hard Spatial Veto Gate: Gemini Active and SFS < veto_threshold?"}
    TMAP --> VETO

    VETO -->|"YES"| REJ_VETO["status = hallucinated, veto_triggered = true, combined = SFS"]
    VETO -->|"NO"| FORMULA["combined = w_s * SFS + w_t * TCS"]

    FORMULA --> THRESH{"combined >= combined_threshold?"}
    THRESH -->|"YES"| SAFE["status = safe"]
    THRESH -->|"NO"| REJ_SCORE["status = hallucinated"]

    SAFE --> STORE["Commit to ChromaDB Sliding Window - FIFO N=5"]
    REJ_VETO --> DROP["Drop from Vector Memory - Anti-Poisoning"]
    REJ_SCORE --> DROP

    STORE --> AUDIT["Record Metadata in AuditStore - eval_history.json"]
    DROP --> AUDIT
    AUDIT --> RESP["Return EvaluationResponse JSON"]
```

### 3.3 Runtime Request Execution Sequence

```mermaid
sequenceDiagram
    participant Client as Client / React UI / VLM App
    participant API as FastAPI (/evaluate)
    participant Mem as TemporalMemory (ChromaDB)
    participant Eval as EvaluatorService
    participant Gemini as Gemini Vision API
    participant Groq as Groq LPU API
    participant Audit as AuditStore

    Client->>API: POST /evaluate (frame_id, image_base64, vlm_text)
    API->>API: Validate request & strip data URI prefix
    API->>Mem: get_recent_context(current_text)
    Mem->>Gemini: embed_content("text-embedding-004") [or MD5 fallback]
    Mem-->>API: Chronological window + semantic context string
    API->>Audit: get_policy()
    API->>Eval: evaluate(frame_id, vlm_text, context, image_b64, policy)
    par Parallel Judges via asyncio.gather
        Eval->>Gemini: Vision prompt + image bytes (via asyncio.to_thread)
        Gemini-->>Eval: JSON {rating, reasoning} -> SFS
    and
        Eval->>Groq: System prompt + context + text (json_object)
        Groq-->>Eval: JSON {rating, reasoning} -> TCS
    end
    Eval->>Eval: Apply Hard Veto Gate or Weighted Formula + Confidence
    Eval-->>API: EvaluationResponse
    alt status == "safe"
        API->>Mem: add_frame(frame_id, vlm_text) + FIFO enforce (max 5)
    else status == "hallucinated"
        Note over API,Mem: Frame dropped from ChromaDB (Anti-Memory-Poisoning)
    end
    API->>Audit: record(eval_result, vlm_text)
    API-->>Client: 200 OK EvaluationResponse + processing_time_ms
```

### 3.4 Video Stream Ingestion & Scene-Cut Architecture

The system supports two synchronized video pathways: browser-based live/uploaded streaming (`VideoEvaluatorTab.jsx`) and server/CLI OpenCV ingestion (`video_evaluator.py`, `run_video_eval.py`).

```mermaid
flowchart LR
    subgraph Browser Stream Path
        VID["Uploaded MP4/WebM or Webcam Stream"] --> CAN["Hidden HTML5 Canvas Capture - JPEG 0.85"]
        CAN --> LOCK["Sequential Queue Lock - inFlightRef + setTimeout"]
        LOCK --> CAPAPI["POST /api/caption -> Non-blocking Gemini Vision"]
        CAPAPI --> EVAL1["POST /evaluate -> Guardrail Verdict"]
        EVAL1 -->|"onEnded"| STOP["Auto-Stop Stream Loop"]
    end

    subgraph OpenCV CLI Path
        FILE["Video File or Webcam Index"] --> CV["OpenCV VideoCapture Sampling"]
        CV --> HIST["HSV 50x60 Color Histogram"]
        HIST -->|"Correlation < 0.55"| RST["Scene Cut Detected -> Reset ChromaDB Memory"]
        HIST -->|"Same Scene"| KEEP["Retain Temporal Context"]
        RST --> CAP2["VLM Caption + process_video_frame"]
        KEEP --> CAP2
    end
```

### 3.5 Unified Full-Stack Deployment Architecture

To eliminate split-hosting CORS issues and fit within free-tier infrastructure, the multi-stage `Dockerfile` compiles the React SPA into static assets and mounts it directly inside the FastAPI server process.

```mermaid
flowchart LR
    subgraph Build Stage 1 - node:20-alpine
        SRC_FE["frontend/ Source Code"] --> NPM["npm install and npm run build"]
        NPM --> DIST["Static Assets - frontend/dist"]
    end

    subgraph Runtime Stage 2 - python:3.10-slim
        REQ["requirements.txt - No PyTorch/HF"] --> PIP["pip install --no-cache-dir"]
        APP_BE["FastAPI Backend Code"] --> UVICORN["Uvicorn Server - Port PORT or 8000"]
        DIST -->|"Mounted via StaticFiles and SPA Fallback"| UVICORN
        PIP --> UVICORN
    end

    USER["User Browser / External API Client"] -->|"HTTPS Single Origin"| UVICORN
    UVICORN <-->|"Cloud APIs"| EXT["Gemini Vision + Embeddings and Groq LPU"]
    UVICORN <-->|"Local Disk"| VOL["chroma_db Volume + eval_history.json"]
```

### 3.6 Component Responsibility Matrix

| Layer | Module / File | Primary Responsibility |
|---|---|---|
| **Configuration** | `app/core/config.py` | Environment configuration via Pydantic `BaseSettings`, API keys, model IDs, default weights & limits |
| **Data Contracts** | `app/schemas.py` | Request sanitization (blank guard, data-URI stripping, 10MB limit), `EvaluationResponse`, `GuardrailPolicyUpdate` |
| **Evaluation Engine** | `app/services/evaluator.py` | Concurrent Spatial + Temporal judging, discrete score maps, Hard Veto Gate, exponential backoff retries, confidence logic |
| **Vector Memory** | `app/services/memory.py` | ChromaDB sliding-window storage, `seq`-ordered restart reload, Gemini `text-embedding-004` + MD5 fallback |
| **Audit & Policy** | `app/services/audit.py` | Thread-safe persistent JSON audit history (max 200 entries), live metrics aggregation, 4 domain policy presets |
| **Video Engine** | `app/services/video_evaluator.py` | OpenCV frame extraction, HSV color histogram scene-cut detection, VLM auto-captioning |
| **API & SPA Host** | `app/main.py` | FastAPI application, 12 REST endpoints, CORS middleware, `/api/caption` thread offloading, static React serving |
| **Logging** | `app/utils/logger.py` | Unified timestamped stream logger across backend services |
| **Frontend Shell** | `frontend/src/App.jsx` | Health polling (15s), offline cold-start alert banner, persistent stats header, 5-tab navigation |
| **Frontend Tabs** | `frontend/src/components/*.jsx` | Single-frame tester, sequential video/webcam evaluator, memory inspector, dual-suite benchmark runner, policy/audit/API console |

---

## Chapter 4: Mathematical Formulation & Algorithmic Details

### 4.1 Discrete Category-to-Score Mapping

Both judges enforce structured JSON output with discrete categorical ratings mapped deterministically to scalar floats in `[0.0, 1.0]`:

- **Spatial Score Map (`SPATIAL_SCORE_MAP`):**
  - `ACCURATE` → `0.95`
  - `MOSTLY_ACCURATE` → `0.75`
  - `INACCURATE` → `0.35`
  - `FABRICATED` → `0.10`
- **Temporal Score Map (`TEMPORAL_SCORE_MAP`):**
  - `CONSISTENT` → `0.95`
  - `MINOR_DEVIATION` → `0.75`
  - `INCONSISTENT` → `0.40`
  - `IMPOSSIBLE` → `0.10`

If a judge call exhausts retries or yields unparseable output after JSON extraction, it returns score `0.0` alongside a populated `judge_warning` diagnostic field.

### 4.2 Hard Spatial Veto Gate & Combined Decision Rule

Let $S \in [0, 1]$ be `sfs_score`, $T \in [0, 1]$ be `tcs_score`, $w_s$ be `spatial_weight`, $w_t$ be `temporal_weight` (subject to $|(w_s + w_t) - 1.0| \le 0.02$), $\tau_c$ be `combined_threshold`, and $\tau_v$ be `veto_threshold`.

1. **Veto Check (when real Gemini Spatial Judge is active):**
   $$\text{veto\_triggered} = (\text{gemini\_active} \land (S < \tau_v))$$
   If $\text{veto\_triggered}$ is true:
   $$\text{combined\_score} = S, \quad \text{status} = \text{"hallucinated"}$$
2. **Weighted Combination (when $S \ge \tau_v$ or in mock-key mode):**
   $$\text{combined\_score} = (w_s \cdot S) + (w_t \cdot T)$$
   $$\text{status} = \begin{cases} \text{"safe"} & \text{if } \text{combined\_score} \ge \tau_c \\ \text{"hallucinated"} & \text{if } \text{combined\_score} < \tau_c \end{cases}$$

**Why the Veto Gate is Mathematically Necessary:**  
Consider an empty road image where the VLM erroneously outputs *"A red car is stopped"* matching prior frames. Suppose the Spatial Judge assigns `INACCURATE` ($S = 0.35$) while the Temporal Judge assigns `CONSISTENT` ($T = 0.95$). Under default weights ($w_s = 0.4, w_t = 0.6, \tau_c = 0.70$):
$$\text{Weighted Score} = (0.4 \times 0.35) + (0.6 \times 0.95) = 0.14 + 0.57 = 0.71 \ge 0.70$$
Without the Hard Veto Gate ($\tau_v = 0.50$), an inaccurate image description would produce a **false safe** verdict. The veto gate intercepts $0.35 < 0.50$ and unconditionally blocks the frame.

### 4.3 Decision Confidence Classification

```python
if veto_triggered:
    confidence = "high"
else:
    distance = abs(combined_score - combined_threshold)
    confidence = "high" if distance >= 0.18 else ("medium" if distance >= 0.08 else "low")
```

### 4.4 Configurable Domain Safety Profiles

| Preset ID | $w_s$ | $w_t$ | $\tau_c$ | $\tau_v$ | Target Domain Rationale |
|---|---|---|---|---|---|
| `balanced` | 0.40 | 0.60 | 0.70 | 0.50 | Default balance favoring temporal continuity with spatial veto |
| `strict_autonomous` | 0.50 | 0.50 | 0.85 | 0.65 | Equal emphasis and strict threshold for autonomous navigation/robotics |
| `medical_clinical` | 0.70 | 0.30 | 0.85 | 0.70 | Heavily spatial-weighted for clinical/radiology accuracy |
| `permissive` | 0.40 | 0.60 | 0.55 | 0.40 | Tolerates rapid camera motion and exploratory captioning |

### 4.5 Hybrid Sliding-Window Memory & Deterministic Fallback Embedding

1. **Chronological Ordering:** Each inserted safe frame receives metadata `{"seq": counter, "timestamp": epoch}`. During service startup, existing records fetched via ChromaDB `.get(include=["metadatas"])` are sorted by `seq`, guaranteeing insertion-order preservation across process restarts.
2. **Duplicate Frame Refresh:** If an evaluated `safe` request reuses an existing `frame_id`, the previous ChromaDB record is deleted and re-inserted at the tail with an incremented `seq`.
3. **FIFO Eviction:** `_enforce_sliding_window()` deletes oldest frame IDs from both `frame_history_keys` and ChromaDB while `len(frame_history_keys) > max_window_size` (default `5`).
4. **Hybrid Context Assembly:**
   - Chronological window frames formatted in insertion order.
   - Semantic query via `chroma_collection.query(query_embeddings=[emb], n_results=min(3, count))`, appending non-window semantically similar historical frames if present.
5. **Embedding Fallback:** When `gemini_client.models.embed_content(model="text-embedding-004", ...)` is unavailable offline, a 768-element vector is constructed by accumulating word counts at `int(md5(word).hexdigest(), 16) % 768` and L2-normalizing the vector (`[x / ||v||_2]`), ensuring valid unit-norm 768-dim vectors in ChromaDB with 0MB model memory.

### 4.6 Scene-Cut Detection & Retry Resilience

- **Scene-Cut Detection (`video_evaluator.py`):** Computes a 2-channel HSV color histogram (`H: 50 bins [0,180]`, `S: 60 bins [0,256]`), normalizes via `NORM_MINMAX`, and compares consecutive frames using Pearson correlation (`cv2.HISTCMP_CORREL`). When correlation drops below `0.55`, a scene cut triggers `memory_manager.clear_memory()` so prior-scene objects do not penalize the new scene.
- **Resilient Retries (`evaluator.py`):** Both `_evaluate_temporal` and `_evaluate_spatial` retry transient `429` (rate limit) and `503` (service unavailable) errors up to 3 attempts with exponential backoff ($2^1=2\text{s}$, $2^2=4\text{s}$).
- **Robust JSON Extraction (`_extract_json`):** Matches ```` ```json {...} ``` ```` code blocks first, falling back to regex extraction of the outermost `{...}` JSON object if models wrap JSON in prose.

---

## Chapter 5: Implementation & Interface Specifications

### 5.1 REST API Reference (`app/main.py`)

| Method | Endpoint | Request Body / Params | Response / Behavior |
|---|---|---|---|
| `GET` | `/health` | — | Returns `status`, active `judges` (`spatial`, `temporal`), `memory_frames_count`, `max_window_size`, active `policy`, and `stats`. |
| `POST` | `/evaluate` | `EvaluationRequest`: `{frame_id, image_base64, vlm_text}` | Runs concurrent Dual-Judge evaluation, stores safe frames in ChromaDB, logs to `AuditStore`, returns `EvaluationResponse`. |
| `POST` | `/api/caption` | `{image_base64}` | Strips optional `data:` URI prefix and runs `video_evaluator_service.generate_vlm_caption` via `asyncio.to_thread` (non-blocking). |
| `GET` | `/memory` | — | Returns `count`, `max_window_size`, assembled `context` string, and `frames` list (`[{frame_id, text}]`). |
| `POST` | `/reset-memory` | — | Clears ChromaDB collection items and resets `frame_history_keys`. |
| `GET` | `/api/stats` | — | Returns total evaluations, safe/hallucinated/veto counts, rejection rate %, avg latency, avg score, memory count, and active policy. |
| `GET` | `/api/history` | Query `?limit=50` (`1..200`) | Returns persisted evaluation audit records (newest first) + stats. |
| `DELETE` | `/api/history` | — | Clears `eval_history.json` and in-memory audit list. |
| `GET` | `/api/policy` | — | Returns `active` policy configuration and all `presets`. |
| `PUT` | `/api/policy` | `GuardrailPolicyUpdate` | Validates weight sum ($\approx 1.0$) and updates active runtime guardrail weights/thresholds. |
| `GET` | `/api/fixtures` | — | Returns curated spatial fixtures (`TEST_CASES`) with Base64 images from `tests/fixtures/`. |
| `GET` | `/api/temporal-benchmark` | — | Returns the 5-frame sequential temporal dataset (`TEMPORAL_SEQUENCE`). |
| `GET` | `/{full_path:path}` | SPA Path | Mounted when `frontend/dist` exists; raises `404` for unknown API paths and serves `index.html` for frontend client routes. |

### 5.2 Payload Contracts (`app/schemas.py`)

#### Request (`EvaluationRequest`)
```json
{
  "frame_id": "cam01_frame_0042",
  "image_base64": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQE...",
  "vlm_text": "A red car is stopped at a traffic light showing red."
}
```
- `frame_id`: 1–128 non-whitespace chars.
- `vlm_text`: 1–5000 non-whitespace chars.
- `image_base64`: Non-empty; optional `data:...;base64,` prefix stripped automatically; bounded at 14,000,000 characters (~10MB binary ceiling).

#### Response (`EvaluationResponse`)
```json
{
  "frame_id": "cam01_frame_0042",
  "status": "safe",
  "sfs_score": 0.95,
  "tcs_score": 0.95,
  "combined_score": 0.95,
  "spatial_reasoning": "[ACCURATE] Red car and red traffic light are visible.",
  "temporal_reasoning": "[CONSISTENT] Progresses logically from prior street frames.",
  "processing_time_ms": 620,
  "veto_triggered": false,
  "confidence": "high",
  "threshold_used": 0.7,
  "judge_warning": null
}
```

### 5.3 Frontend Dashboard Modules (`frontend/src/`)

- **`App.jsx`:** Polls `/health` every 15s, renders a cold-start/offline reconnection banner when unreachable, syncs persistent global counters across refreshes, and hosts 5 navigation tabs.
- **`ScoreGauge.jsx`:** SVG ring progress visualization using circumference & dash-offset CSS transitions (`0.6s ease-in-out`).
- **`SingleFrameTab.jsx`:** Displays 4 quick-test fixture cards, drag-or-click image upload, Gemini Auto-Caption trigger, Factual vs. Hallucination Trap quick loaders, Confidence + Policy pills, Hard Veto Gate alert banner, 3 gauges, and dual reasoning panels.
- **`VideoEvaluatorTab.jsx`:** Supports MP4/WebM upload and WebRTC `getUserMedia` webcam capture (`640x360`), adjustable `1s–5s` interval slider, hidden `<canvas>` JPEG frame extraction, sequential `inFlightRef` + `setTimeout` scheduling to preserve strict temporal ordering, `onEnded` auto-stop, memory reset on new upload, live telemetry panel, and a 20-frame scrollable filmstrip history.
- **`MemoryInspectorTab.jsx`:** Visualizes active `#1..#N` window cards, displays exact prompt injection context string, provides manual refresh/clear controls, and documents Anti-Memory-Poisoning rules.
- **`BenchmarkTab.jsx`:** Supports `Full Suite (13)`, `Spatial (8)`, and `Temporal Seq (5)` modes. Spatial fixtures reset ChromaDB memory before each independent static scene to avoid false temporal contamination, whereas the 5-frame Temporal Sequence retains memory continuously across frames `seq_001`→`seq_005` to verify dragon trap rejection and recovery. Rows expand to reveal dual-judge reasoning, and full telemetry exports as JSON.
- **`AuditPolicyTab.jsx`:** Exposes 4 domain preset cards, interactive weight/threshold/veto sliders (`PUT /api/policy`), filterable audit log table (`All`, `Safe`, `Blocked`, `Vetoed`) with CSV export and clear controls, and live-URL cURL + Python SDK integration code with Swagger `/docs` launch link.

### 5.4 Plug-and-Play VLM Middleware Pattern

External systems integrate `MultiModel-Guardrail` immediately after upstream VLM caption generation:
1. Send `{frame_id, image_base64, vlm_text}` to `POST /evaluate`.
2. If `status == "safe"`, forward `vlm_text` downstream.
3. If `status == "hallucinated"`, execute one of three interception strategies:
   - **Self-Correction Retry:** Inject `spatial_reasoning` and `temporal_reasoning` back into the VLM prompt and regenerate.
   - **Deterministic Safe Fallback:** Switch safety-critical actuators/UI into a safe fallback state when `veto_triggered == true`.
   - **Human Escalation & Audit:** Flag the event in persistent audit logs for compliance review.

---

## Chapter 6: Cloud Engineering, Containerization & Optimization

### 6.1 Multi-Stage Container & Blueprint Configuration
- **`Dockerfile`:**
  - Stage 1 (`node:20-alpine`): Installs npm dependencies and builds React 19 production bundle (`dist/`).
  - Stage 2 (`python:3.10-slim`): Installs `curl` and 16 lightweight packages from `requirements.txt`, copies backend files + `frontend/dist`, exposes port `8000`, and starts `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`.
- **`docker-compose.yml`:** Orchestrates the unified service on port `8000:8000` with a persistent bind volume `./chroma_db:/app/chroma_db` and `.env` injection.
- **`render.yaml`:** Declares Render `web` Docker service on the `free` plan (`region: oregon`) with `CHROMA_PERSIST_DIR="./chroma_db"` and `LANGCHAIN_TRACING_V2="false"`.

### 6.2 Engineering Case Studies Resolved During Development

1. **Render 512MB Free Tier OOM Crash (`>512Mi` exceeded):**
   - *Root Cause:* Local `BAAI/bge-small-en-v1.5` embedding stack (`torch`, `sentence-transformers`, `llama-index`) consumed ~700MB–800MB+ RAM on container boot.
   - *Resolution:* Re-architected `memory.py` to call Gemini Cloud `text-embedding-004` embeddings (0MB local RAM) with deterministic hash fallback and pruned PyTorch/LlamaIndex/Streamlit from `requirements.txt`, cutting runtime memory under 150MB.
2. **30–60s Evaluation Latency Spike (LangSmith 403 Retries):**
   - *Root Cause:* Tracing enabled (`LANGCHAIN_TRACING_V2="true"`) with an expired LangSmith key triggered repeated synchronous/async 403 connection retries per request.
   - *Resolution:* Defaulted `LANGCHAIN_TRACING_V2="false"` in `.env.example`, `render.yaml`, and environment config unless an active key is supplied.
3. **Event-Loop Blocking & Streaming Frame Race Condition:**
   - *Root Cause:* Sync Gemini captioning inside `async def generate_caption` blocked the FastAPI loop, while `setInterval` in `VideoEvaluatorTab` queued overlapping requests faster than cloud judge latency.
   - *Resolution:* Wrapped caption generation in `await asyncio.to_thread(...)` and replaced blind intervals with an `inFlightRef`-guarded `setTimeout` chain.

---

## Chapter 7: Testing & Verification Results

### 7.1 Curated Multimodal Dataset (`tests/test_dataset.py`)
- **Spatial Test Cases (`TEST_CASES`, 4 scenes × 2 = 8 evaluations):** Real fixture photographs (`car_on_street.jpg`, `traffic_light.jpg`, `parking_lot.jpg`, `empty_road.jpg`) paired with factual descriptions (`expected: safe`) and fabricated hallucination traps (`expected: hallucinated`).
- **Temporal Sequence (`TEMPORAL_SEQUENCE`, 5 sequential frames):** `seq_001` (driving on street → `safe`) → `seq_002` (approaching intersection → `safe`) → `seq_003` (stopped at red light → `safe`) → `seq_004` (purple dragon breathing fire over parking lot → `hallucinated` trap) → `seq_005` (empty road recovery → `safe`, validating absence of memory poisoning).

### 7.2 Automated Verification Observed in Session

1. **Offline Unit & FastAPI Endpoint Suite ([`tests/test_api_unit.py`](../tests/test_api_unit.py)):**
   - Executed via `.\omniguard\Scripts\python -m unittest tests/test_api_unit.py -v` after final code edits (`TestClient` + `AsyncMock` mocked judges, real ChromaDB persistence + MD5 deterministic embedding fallback in offline environment).
   - **Observed Result:** **8 tests ran in 1.802s — OK (8/8 passed):**
     - `test_veto_gate_rejects_low_spatial_despite_high_temporal`
     - `test_weighted_formula_safe_and_hallucinated`
     - `test_custom_policy_override_applies`
     - `test_extract_json_handles_fences_and_prose`
     - `test_strips_data_uri_prefix_from_image_base64`
     - `test_rejects_blank_vlm_text`
     - `test_health_and_policy_and_fixtures_endpoints` (including 400 validation check on invalid weight sum and 404 SPA guard on missing `/api/does-not-exist`)
     - `test_evaluate_endpoint_and_memory_and_audit_flow` (verifying `/evaluate` → ChromaDB storage → `/api/history` → `/api/stats`)
2. **Frontend Static Lint & Production Build:**
   - Executed `npm run lint` (`oxlint`) → **0 warnings, 0 errors** across 10 source files.
   - Executed `npm run build` (`vite build`) → **Built cleanly in 993ms** (`dist/index.html`, `dist/assets/index-Cy-ehXKi.css`, `dist/assets/index-Cp548_eu.js`).
3. **Additional Project Test Scripts (Live Environment):**
   - `tests/test_unit.py`: Pytest unit suite covering veto gate, score maps, `TemporalMemory` mock isolation, and Pydantic validation (requires `pytest` installed via `requirements.txt`; not installed in local `omniguard` virtualenv).
   - `tests/test_pipeline.py` & `tests/test_multimodal.py`: End-to-end live API accuracy scripts against a running server with active Gemini and Groq API keys (not executed in offline sandbox without external network access).

---

## Chapter 8: Limitations, Future Scope & Conclusion

### 8.1 Current Limitations
1. **Whole-Caption Spatial Scoring:** Evaluating an entire caption as one discrete category can allow partial hallucinations inside multi-object descriptions to score `MOSTLY_ACCURATE`.
2. **Text-Only Temporal Window:** The Temporal Judge inspects prior captions stored in ChromaDB rather than raw past keyframes.
3. **Single-Stream Global Memory:** ChromaDB maintains one global sliding-window collection rather than per-user/per-camera isolated namespaces, and API endpoints currently operate without token authentication.
4. **Per-Frame Cloud Latency:** Every frame invokes cloud judge APIs without local pre-filtering, limiting sustained high-FPS throughput.

### 8.2 Future Scope (v3.0 Roadmap)
1. **Atomic Claim Decomposition (*FActScore / FaithScore* Style):** Decompose captions into atomic visual propositions and verify each claim independently with strict JSON schema output.
2. **Two-Stage Cascaded Guardrail Architecture:** Introduce a millisecond GPU Stage-1 filter using **SigLIP / CLIP**, **Grounding DINO / OWLv2** bounding-box grounding, and HSV frame-difference caching before escalating uncertain frames to Stage-2 LLM Judges.
3. **Visual Scene-Graph & Multi-Keyframe Memory:** Track structured entity state transitions alongside visual embeddings.
4. **Multi-Tenant Scaling & Academic Benchmarks:** Add `session_id` ChromaDB partitioning, API-key/JWT auth, Redis/PostgreSQL audit backing, and formal evaluation on **POPE**, **CHAIR**, and **MMHal-Bench**.

### 8.3 Conclusion
`MultiModel-Guardrail v2.0` demonstrates an end-to-end, production-oriented architecture for mitigating spatial and temporal hallucinations in Vision-Language Models. By combining parallel Gemini Vision and Groq LLM judging, deterministic discrete scoring, a mathematically motivated Hard Spatial Veto Gate, Anti-Memory-Poisoning in ChromaDB, runtime safety policies, and cloud-optimized <150MB single-container deployment, the platform bridges theoretical AI safety concepts with an immediately integrable real-world guardrail service.
