# MultiModel-Guardrail — Evaluation Methodology & Future Scope (PPT Reference)

> Ready-to-use content for presentation slides covering **Current Dual-Judge Methodology**, **Strengths & Limitations**, **Next-Gen SOTA Evaluation Roadmap**, and **Viva Q&A**.

---

## Slide 1: Current Evaluation Methodology (Why Dual-Judge?)

**Title:** *Dual-Judge Architecture: Real-Time Zero-GPU Multimodal Verification*

- **Parallel Judges (`asyncio.gather`):**
  - **Spatial Judge (Gemini Vision):** Verifies objects, colors, positions, and actions directly against raw image pixels → produces **SFS** (`0.00–1.00`).
  - **Temporal Judge (Groq LPU LLM):** Checks physical continuity against the last `5` verified safe frames in **ChromaDB** → produces **TCS** (`0.00–1.00`).
- **Deterministic Discrete Scoring:**
  - Judges select discrete rubric categories (`ACCURATE`, `MOSTLY_ACCURATE`, `INACCURATE`, `FABRICATED` | `CONSISTENT`, `MINOR_DEVIATION`, `INCONSISTENT`, `IMPOSSIBLE`) mapped to fixed scores — eliminating LLM decimal-guessing variance.
- **Hard Spatial Veto Gate:**
  - If `SFS < 0.50`, frame is **unconditionally rejected (`HALLUCINATED`)** even if `TCS` is high — blocking false-safe memory carry-over.
- **Weighted Policy Formula (Configurable Runtime Presets):**
  - Default (`Balanced`): `Combined = 0.4 × SFS + 0.6 × TCS` (accepted if `>= 0.70`).
  - Domain profiles: *Strict Autonomous*, *Medical / Clinical*, *Permissive*, and *Custom*.
- **Anti-Memory-Poisoning Defense:**
  - Only verified `SAFE` frames are committed to ChromaDB; rejected hallucinations never enter the sliding window.
- **Cloud-Native Footprint (<150MB RAM):**
  - Uses Gemini `text-embedding-004` cloud embeddings (with deterministic offline fallback) instead of local PyTorch/HuggingFace weights, running cleanly inside Render's 512MB Free Tier container.

---

## Slide 2: Current Approach — Strengths vs. Known Limitations

| Dimension | Current Implementation (v2.0) | Known Limitation in Production |
|---|---|---|
| **Spatial Verification** | Whole-caption evaluation by Gemini Vision (`SFS`) | Subtle partial hallucinations (e.g., 4 true facts + 1 fabricated detail) can score `MOSTLY_ACCURATE (0.75)` and pass. |
| **Temporal Context** | Text-only history of last 5 frames stored in ChromaDB | Temporal Judge does not see raw past keyframes; unmentioned background details in earlier captions aren't tracked visually. |
| **Inference Latency & Cost** | Every evaluated frame calls 2 cloud LLM/VLM APIs | High-FPS streams (30 FPS CCTV / robotics) face rate limits, API cost, and ~500–2000ms per-frame latency. |
| **Ground-Truth Benchmarking** | 4 spatial fixture scenes (8 cases) + 5-frame temporal sequence | Lightweight regression suite; not yet scored on large-scale academic VLM hallucination datasets. |

---

## Slide 3: Future Scope — Next-Gen Evaluation Architecture (v3.0 Roadmap)

**Title:** *Evolution Toward a Production-Grade Cascaded Multimodal Guardrail*

### 1. Atomic Claim Decomposition (*FActScore / FaithScore Style*)
- Break each VLM caption into atomic visual claims (e.g., `["car is red", "stopped at traffic light", "pedestrian on crosswalk"]`).
- Run per-claim visual entailment + structured JSON `response_schema` output.
- **Impact:** Catches partial/subtle hallucinations and pinpoints the exact hallucinated phrase.

### 2. Two-Stage Cascaded Guardrail (*Edge Filter → LLM Jury*)
```mermaid
flowchart LR
    F["Incoming Video Frame + VLM Text"] --> S1["Stage 1: Fast Local Gate (<20ms)<br/>HSV Frame Cache + SigLIP / Grounding DINO"]
    S1 -->|"Static Frame Cache Hit"| OK1["Reuse Verified Verdict (Zero API Cost)"]
    S1 -->|"Clear Object Mismatch"| REJ1["Instant Spatial Reject"]
    S1 -->|"Borderline / Scene Change"| S2["Stage 2: Dual-Judge + Atomic Claims<br/>Vision Judge + Temporal Scene Graph"]
    S2 --> V{"Combined >= Policy<br/>& SFS >= Veto?"}
    V -->|"Yes (SAFE)"| MEM["Commit to Temporal Memory + Audit Log"]
    V -->|"No (HALLUCINATED)"| DROP["Intercept, Drop & Alert"]
```
- **Stage 1 (Millisecond Edge Gate — GPU Node):** Use **CLIP / SigLIP** similarity + **Grounding DINO / OWLv2** open-vocabulary bounding-box verification + frame-change caching to filter obvious matches/mismatches at near-zero cost.
- **Stage 2 (Semantic LLM Jury):** Escalate only dynamic or uncertain frames to Vision + Temporal LLM Judges.

### 3. Visual Scene-Graph & Multi-Keyframe Temporal Memory
- Track structured entity state across frames (`{object_id, attributes, position, status}`) alongside keyframe visual embeddings, eliminating ambiguity from text-only history.

### 4. Academic Benchmarking & Enterprise Infrastructure
- **Benchmarks:** Evaluate precision, recall, F1, and false-rejection rate on **POPE**, **CHAIR (`CHAIR_s`, `CHAIR_i`)**, and **MMHal-Bench**.
- **Enterprise Scaling:** API Key / JWT authentication on `/evaluate`, Redis/PostgreSQL audit backing store, and Prometheus/OpenTelemetry latency telemetry.

---

## Slide 4: Summary Comparison (For Final Slide Table)

| Feature | Current Prototype (v2.0 Live) | Future Production System (v3.0) |
|---|---|---|
| **Compute Target** | Free Cloud CPU (512MB RAM, No GPU) | Hybrid Edge + GPU Inference Cluster |
| **Spatial Judge** | Single-pass Gemini Vision Rubric | Grounding DINO + Atomic Claim NLI |
| **Temporal Memory** | ChromaDB Text Sliding Window (`N=5`) | Structured Scene Graph + Keyframe Embeddings |
| **Streaming Efficiency** | Sequential Client Frame Sampling | Frame-Diff Caching + Stage-1 SigLIP Pre-Filter |
| **Validation Scale** | Custom 13-Case Multimodal Suite | POPE + CHAIR + MMHal-Bench Metrics |

---

## Slide 5: Viva / Jury Q&A Cheat Sheet

**Q1: Why didn't you use CLIP, YOLO, or HuggingFace embeddings in the deployed version?**
> Local PyTorch + transformer weights consume ~700MB–2GB+ RAM, causing Out-of-Memory crashes on Render's 512MB Free Tier. Replacing local embeddings with Gemini Cloud Embeddings reduced startup footprint to <150MB while preserving semantic + chronological vector retrieval. Moving to a 2-stage Grounding DINO / SigLIP cascade on GPU nodes is our #1 Future Scope upgrade.

**Q2: What is the biggest weakness of LLM-as-a-Judge in VLMs, and how do you mitigate it?**
> Whole-sentence scoring can suffer from score variance and self-bias. We mitigate variance using **discrete rubric categories** mapped to fixed deterministic scores plus a **Hard Spatial Veto Gate** (`SFS < 0.50`). In v3.0, **Atomic Claim Decomposition** solves partial hallucinations inside multi-object captions.

**Q3: How do you stop a hallucination in Frame 4 from corrupting Frame 5?**
> **Conditional Memory Storage (Anti-Memory-Poisoning):** Our `/evaluate` pipeline only commits frames with `status == "safe"` into ChromaDB. Blocked frames are recorded in the persistent Audit Trail (`eval_history.json`) but dropped from temporal context.

**Q4: How does an external VLM application actually connect to MultiModel-Guardrail?**
> MultiModel-Guardrail exposes a model-agnostic REST API (`POST /evaluate`). Right after any VLM (GPT-4o, LLaVA, Qwen-VL, Gemini) generates a caption for an image/frame, the client app sends `{frame_id, image_base64, vlm_text}` to `/evaluate` before showing or acting on the output.

**Q5: How do you scale this if multiple cameras or users hit the API simultaneously?**
> Currently v2.0 serves as a single-stream microservice (resetting the global sliding window via `POST /reset-memory` on new streams). For multi-tenant production, `EvaluationRequest` can accept a `session_id` / `stream_id` to isolate per-stream ChromaDB namespaces behind API-key authentication and Redis/PostgreSQL audit storage.

---

## Slide 6: Plug-and-Play VLM Middleware Pattern (API Architecture)

**Title:** *Integrating MultiModel-Guardrail After Any VLM*

```mermaid
flowchart LR
    IMG["Camera / Image Frame"] --> VLM["Any Target VLM<br/>(GPT-4o / LLaVA / Qwen-VL / Gemini)"]
    IMG --> API["POST /evaluate<br/>MultiModel-Guardrail"]
    VLM -->|"Generated VLM Caption"| API
    API -->|"status == safe"| ALLOW["Deliver Verified Output + Commit Memory"]
    API -->|"status == hallucinated"| ACT["Intercept:<br/>1. Block / Safe Fallback<br/>2. Self-Correct Retry Loop<br/>3. Log to Audit Trail"]
```

- **Request (`POST /evaluate`):** `{ "frame_id": "...", "image_base64": "...", "vlm_text": "..." }` (accepts raw base64 or `data:image/...;base64,...` URI).
- **Verdict (`EvaluationResponse`):** Returns `status` (`safe` | `hallucinated`), `sfs_score`, `tcs_score`, `combined_score`, `veto_triggered`, `confidence`, `threshold_used`, and dual-judge reasoning.
- **3 Real-World Interception Actions:**
  1. **Self-Correction Retry:** Feed `spatial_reasoning` / `temporal_reasoning` back to the VLM prompt and re-generate.
  2. **Deterministic Safe Fallback:** Switch Autonomous / Robotics / Medical workflows to safe fallback mode when `veto_triggered == true`.
  3. **Compliance Audit Logging:** Export blocked events via `GET /api/history` or Dashboard CSV/JSON export.

