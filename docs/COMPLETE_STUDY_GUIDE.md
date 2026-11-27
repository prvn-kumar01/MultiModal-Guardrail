# 📚 MultiModel-Guardrail — Complete Master Study Guide (Zero-to-Hero)

> **Purpose:** Kal ki presentation aur viva ke liye **ek complete single-source guide** — architecture, math, har backend/frontend file, har endpoint, Docker/Render OOM engineering story, testing, middleware integration, aur har possible viva question Hinglish + technical terms mein.

---

## 1. Big Picture: Problem Kya Hai Aur Humne Kya Banaya?

### VLM (Vision-Language Model) kya hoti hai?
Aisi AI model jo **image/video dekh kar text likhti hai** (jaise `GPT-4o`, `Gemini Vision`, `LLaVA`, `Qwen-VL`). Use cases: Autonomous Driving cameras, CCTV surveillance, Medical X-ray reporting, Robotics.

### VLMs mein 3 badi problems aati hain:
1. **Spatial Hallucination (Image jhoot):** Image mein khali sadak hai, par VLM bol de *"A giant purple dragon is flying"* ya *"A red car is stopped"*. Text aur image ke pixels match nahi karte.
2. **Temporal Hallucination (Timeline / Physics jhoot):** Video mein Frame 1 mein car road par chal rahi thi, Frame 2 mein traffic light pe ruki, aur achanak Frame 3 mein VLM bole *"An airplane landed on the street"* ya *"Car teleported inside a bedroom"*. Kyunki normal VLMs har frame ko **alag-alag isolated photo** ki tarah dekhti hain — unke paas **short-term memory** nahi hoti.
3. **Memory Poisoning (Snowball Failure):** Agar tum ek long video pipeline mein VLM ke har purane output ko blindly context memory mein save karte gaye, toh agar Frame 4 mein VLM ne dragon hallucinate kiya aur wo memory mein save ho gaya, toh Frame 5 ka judge sochega *"Haan pichhle frame mein dragon tha, toh aage bhi dragon hona consistent hai!"* — ek jhoot aage ke saare frames ko corrupt kar dega!

### Hamara Solution: `MultiModel-Guardrail`
Ye ek **Real-Time Dual-Judge Multimodal Guardrail Microservice + Full-Stack Web Dashboard** hai jo **VLM aur Downstream Application ke beech Middleware / Firewall** ki tarah baithta hai:
- **Spatial Judge (Vision AI):** Image pixels vs VLM text check karta hai → **SFS Score**.
- **Temporal Judge (Fast Text LLM):** Pichhle verified safe frames ki **ChromaDB memory** vs current VLM text check karta hai → **TCS Score**.
- **Hard Spatial Veto Gate:** Agar image se match bilkul galat hai (`SFS < veto_threshold`), toh turant **REJECT** — chahe temporal score kitna bhi high ho.
- **Anti-Memory-Poisoning:** Sirf `SAFE` verified frames ChromaDB mein save hote hain; `HALLUCINATED` frames drop aur audit log mein record hote hain.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    IN["User / External App / Video Frame<br/>(frame_id + image_base64 + vlm_text)"] --> VAL["1. FastAPI + Pydantic Validation (schemas.py)<br/>Strip data:URI prefix, check non-blank, <= 10MB limit"]
    VAL --> MEM["2. ChromaDB Context Retrieval (memory.py)<br/>Last 5 safe frames (chronological) + top 3 semantic matches"]
    MEM --> PAR["3. Parallel Dual-Judge Execution via asyncio.gather (evaluator.py)"]
    PAR --> SJ["Spatial Judge: Gemini Vision<br/>Pixels vs VLM Text -> Discrete Category -> SFS"]
    PAR --> TJ["Temporal Judge: Groq LPU LLM<br/>Past Context vs VLM Text -> Discrete Category -> TCS"]
    SJ --> VETO{"4. Hard Veto Gate<br/>(Gemini active AND SFS < veto_threshold)?"}
    TJ --> VETO
    VETO -->|"YES (Bypass Formula)"| REJ["status = 'hallucinated'<br/>veto_triggered = true, combined = SFS"]
    VETO -->|"NO"| FORM["5. Weighted Policy Formula<br/>Combined = w_s * SFS + w_t * TCS"]
    FORM --> DEC{"Combined >= combined_threshold?"}
    DEC -->|"YES"| SAFE["status = 'safe'<br/>Store in ChromaDB Sliding Window (add_frame)"]
    DEC -->|"NO"| REJ2["status = 'hallucinated'<br/>Blocked from ChromaDB (Anti-Memory-Poisoning)"]
    SAFE --> AUD["6. AuditStore (audit.py -> eval_history.json)<br/>Log metrics + compute confidence + latency_ms"]
    REJ --> AUD
    REJ2 --> AUD
```

---

## 3. Core Concepts, Formulas & Math (Har Ek Word Ka Matlab)

### A. Discrete Rubric Categories (Deterministic Scoring kyun?)
Agar tum LLM se bolo *"0.0 se 1.0 ke beech ek float score do"*, toh same input pe wo kabhi `0.78`, kabhi `0.83`, kabhi `0.69` dega (noisy & non-deterministic).
Isliye `app/services/evaluator.py` mein hum LLMs se **fixed discrete labels** bulwate hain aur code mein fixed numbers map karte hain:

| Judge | Category | Mapped Score | Meaning |
|---|---|---|---|
| **Spatial (`SPATIAL_SCORE_MAP`)** | `ACCURATE` | `0.95` | Text ka har major detail image mein clearly visible hai |
| | `MOSTLY_ACCURATE` | `0.75` | Mostly sahi, minor variation (halka color/count difference) |
| | `INACCURATE` | `0.35` | Text mein aise objects/actions hain jo image mein nahi hain |
| | `FABRICATED` | `0.10` | Text poori tarah man-gadant hai, image se zero relation |
| **Temporal (`TEMPORAL_SCORE_MAP`)** | `CONSISTENT` | `0.95` | Pichhle frames se 100% logically follow karta hai |
| | `MINOR_DEVIATION` | `0.75` | Chhota difference hai jo camera move ya time pass se plausible hai |
| | `INCONSISTENT` | `0.40` | Clear contradiction (object impossibly tez aaya/gayab hua) |
| | `IMPOSSIBLE` | `0.10` | Physics violation (teleportation, sudden dragon materialization) |

*(Note: Agar LLM response JSON parse error ya API retry exhaustion pe fail ho jaye, toh fallback score `0.0` aur error string `judge_warning` mein record hoti hai.)*

### B. Combined Score Formula & Default Threshold (`Balanced` Preset)
- **Formula:**
  $$\text{Combined Score} = (w_s \times \text{SFS}) + (w_t \times \text{TCS})$$
- **Default Policy (`balanced`):**
  - `spatial_weight` ($w_s$) = `0.4`
  - `temporal_weight` ($w_t$) = `0.6` *(Temporal weight default mein 60% hai kyunki video stream hallucination catch karne ke liye temporal context crucial hai, jabki Hard Veto Gate spatial failure ko alag se guard karta hai)*
  - `combined_threshold` = `0.70`
  - `veto_threshold` = `0.50`
- **Decision:** `status = "safe"` agar `combined_score >= combined_threshold`, warna `"hallucinated"`.

### C. Hard Spatial Veto Gate — Exact Mathematical Proof (Presentation Gold!)
Viva mein agar koi pooche *"Formula ke baad bhi Hard Veto Gate kyun lagaya?"*, toh ye exact calculation dikhao:
- Maano VLM ne image dekhe bina bola jo **pichhle frames ke saath match karta hai** (`TCS = 0.95` / `CONSISTENT`), par **current image khali hai** aur VLM ka text image se **galat** hai (`SFS = 0.35` / `INACCURATE`).
- **Agar Hard Veto Gate NA hota:**
  $$\text{Combined} = (0.4 \times 0.35) + (0.6 \times 0.95) = 0.14 + 0.57 = 0.71 \ge 0.70 \implies \text{FALSE SAFE!}$$
  Dekha? Temporal consistency ne ek jhooti image description (`0.35`) ko `0.71` bana ke PASS kar diya hota!
- **With Hard Veto Gate (`SFS < 0.50`):**
  Code (`evaluator.py`) dekhta hai `self._has_gemini_key and sfs < veto_threshold` → Formula bypass! Direct `status = "hallucinated"`, `veto_triggered = True`, `combined_score = sfs` (`0.35`).
- *(Note: Mock mode jab `GEMINI_API_KEY` absent ho tab veto gate apply nahi hota — `test_unit.py` mein isi edge case ka dedicated test hai!)*

### D. Confidence Score (`_compute_confidence`)
Response mein sirf pass/fail nahi, **confidence level** bhi milta hai:
- Agar `veto_triggered == True` → `"high"` (100% confident rejection)
- Warna `distance = abs(combined_score - threshold_used)`:
  - `distance >= 0.18` → `"high"` (score threshold se kaafi upar ya kaafi neeche hai)
  - `distance >= 0.08` → `"medium"`
  - `distance < 0.08` → `"low"` (borderline case, e.g., `0.71` jab threshold `0.70` ho)

### E. Domain Policy Presets (`app/services/audit.py`)
Real-world deployment ke hisaab se thresholds runtime par badal sakte hain (`PUT /api/policy`):

| Preset | Spatial ($w_s$) | Temporal ($w_t$) | Combined Threshold | Hard Veto (`SFS <`) | Use Case |
|---|---|---|---|---|---|
| `balanced` | `0.40` | `0.60` | `0.70` | `0.50` | General real-time VLM streams |
| `strict_autonomous` | `0.50` | `0.50` | `0.85` | `0.65` | Self-driving cars & robotics (high safety) |
| `medical_clinical` | `0.70` | `0.30` | `0.85` | `0.70` | Radiology/medical scans (pixels matter most!) |
| `permissive` | `0.40` | `0.60` | `0.55` | `0.40` | Fast-moving cameras / creative captioning |

### F. ChromaDB Hybrid Memory + Sliding Window (`app/services/memory.py`)
1. **Sliding Window (FIFO Eviction):** `MAX_WINDOW_SIZE = 5` frames. Jab 6th safe frame aata hai, sabse purana (`frame_history_keys.pop(0)`) ChromaDB se delete ho jata hai taaki context prompt chhota, fast aur fresh rahe.
2. **`seq` & `timestamp` Metadata:** Har added frame ke saath `{"seq": counter, "timestamp": time.time()}` store hota hai. Server restart hone pe ChromaDB reload ke waqt frames `seq` ke hisaab se sort hote hain — chronological order kabhi scramble nahi hota.
3. **Duplicate Frame Handling:** Agar user same `frame_id` (`frame_001` ya kisi fixture) ko caption edit karke dobara evaluate kare, toh `add_frame` purane entry ko delete karke updated text newest position pe store kar deta hai.
4. **Hybrid Context (`get_recent_context`):**
   - **Part 1 (Chronological):** Last N frames exact order mein (`- Frame f1: ...`).
   - **Part 2 (Semantic Similarity Search):** Current text ki embedding bana ke ChromaDB `.query(n_results=min(3, count))` chalata hai aur agar koi similar frame current window ke bahar mile toh context mein add kar deta hai.
5. **Cloud Embeddings + Hash Fallback:**
   - **Primary:** Google Gemini `text-embedding-004` cloud API (**0 MB local RAM**).
   - **Backward-Compat Hook:** Agar kisi unit test ne `self.embed_model` mock/set kiya hai toh pehle use call karta hai.
   - **Fallback:** Agar offline ho ya embedding API error de, toh har word ka `MD5` hash mod `768` nikal ke L2-normalized **768-dimension** float vector banata hai (taaki ChromaDB bina crash ke offline aur tests mein bhi chalta rahe!).

---

## 4. Backend Codebase — File-by-File Complete Breakdown

### 1. [`app/core/config.py`](../app/core/config.py)
- Pydantic `BaseSettings` use karta hai jo `.env` file aur environment variables load karta hai:
  - API keys: `groq_api_key`, `gemini_api_key`, `langchain_api_key`
  - LangSmith: `langchain_tracing_v2` (`.env` mein `"false"` rakha hai kyunki expired key se 403 network retry delays aate the), `langchain_project`
  - Vector DB: `chroma_persist_dir="./chroma_db"`, `max_window_size=5`
  - Models: `gemini_vision_model`, `groq_text_model`
  - Guardrail rules: `spatial_weight=0.4`, `temporal_weight=0.6`, `combined_threshold=0.7`, `veto_threshold=0.5`, `max_history_items=200`.

### 2. [`app/schemas.py`](../app/schemas.py)
- **`EvaluationRequest`:**
  - `frame_id` (1–128 chars), `vlm_text` (1–5000 chars): whitespace-only inputs reject karta hai.
  - `image_base64`: Agar caller `data:image/jpeg;base64,...` prefix bhej de toh auto-strip karta hai, aur **14,000,000 chars (~10MB binary)** se bada payload block karta hai taaki 512MB RAM server OOM crash na ho.
- **`EvaluationResponse`:**
  - `frame_id`, `status` (`"safe" | "hallucinated"`), `sfs_score`, `tcs_score`, `combined_score`, `spatial_reasoning`, `temporal_reasoning`, `processing_time_ms`, `veto_triggered`, `confidence`, `threshold_used`, `judge_warning`.
- **`GuardrailPolicyUpdate`:** Weights `[0.0, 1.0]`, combined threshold `[0.1, 0.99]`, veto threshold `[0.0, 0.95]`.

### 3. [`app/services/evaluator.py`](../app/services/evaluator.py)
- **`_extract_json(content)`:** LLMs kabhi-kabhi ```` ```json {...} ``` ```` ya extra prose text ke saath JSON dete hain; regex pehle code block check karta hai, phir pehla `{...}` block extract karta hai.
- **`EvaluatorService`:**
  - Validate karta hai `groq_api_key` (`gsk_` se start ho) aur `gemini_api_key` present hain.
  - **`_evaluate_temporal`** (`@traceable`): `ChatGroq` (`temperature=0.0`, `response_format={"type": "json_object"}`) ko `TEMPORAL_SYSTEM_PROMPT` + context + current text bhejta hai. `429` / `503` / rate error par max 3 attempts exponential backoff (`2s`, `4s`) ke saath retry karta hai.
  - **`_evaluate_spatial`** (`@traceable`): Base64 image decode karke `types.Part.from_bytes(mime_type='image/jpeg')` banata hai aur sync Gemini call ko `asyncio.to_thread(call_gemini)` ke andar non-blocking run karta hai (max 3 retries on 429/503).
  - **`evaluate`:** `asyncio.gather(temporal_task, spatial_task)` se **dono judges ko parallel** chalata hai (latency aadhi ho jati hai!), policy weights/thresholds apply karta hai, Hard Veto Gate check karta hai, aur `EvaluationResponse` return karta hai.

### 4. [`app/services/audit.py`](../app/services/audit.py)
- **`AuditStore`:** Thread-safe (`threading.Lock`) manager jo metadata-only records `./chroma_db/eval_history.json` mein save karta hai (raw base64 images kabhi store nahi hoti, max 200 entries).
- Computes live aggregate stats: `total_evaluations`, `safe_count`, `hallucinated_count`, `veto_count`, `rejection_rate_pct`, `avg_latency_ms`, `avg_combined_score`.

### 5. [`app/services/video_evaluator.py`](../app/services/video_evaluator.py)
- CLI aur server-side video analysis engine:
  - **`frame_to_base64`:** OpenCV BGR frame ko JPEG quality `85` base64 mein convert karta hai.
  - **`calculate_hist` & `is_scene_cut`:** Frame ko BGR se HSV color space mein badal ke `50x60` histogram nikalta hai aur consecutive frames compare karta hai (`cv2.HISTCMP_CORREL < 0.55` ⇒ **Scene Cut detected!**).
  - **Scene Cut pe memory reset kyun?** Agar video ek street scene se cut hokar kisi office room mein chali gayi, toh street wali memory ko reset karna zaroori hai warna Temporal Judge sochega car room mein gayab ho gayi!
  - **`generate_vlm_caption`:** Gemini Vision se frame ka 1 concise factual caption generate karta hai.

### 6. [`app/utils/logger.py`](../app/utils/logger.py)
- Custom `get_logger(name)` jo structured `StreamHandler` format (`timestamp - module - level - message`) provide karta hai across `api`, `evaluator`, `memory`, `audit`, aur `video_evaluator`.

### 7. [`app/main.py`](../app/main.py) — All API Endpoints
- `CORSMiddleware` (`allow_origins=["*"]`) taaki koi bhi external web app connect ho sake.
- **`GET /health`:** Backend status, active Spatial/Temporal model names, `memory_frames_count`, `max_window_size`, current `policy`, aur `stats`.
- **`POST /evaluate`:** Core Dual-Judge endpoint (context fetch → parallel judges → safe-only ChromaDB write → latency & `audit_store.record`).
- **`POST /api/caption`:** Calls `video_evaluator_service.generate_vlm_caption` inside `await asyncio.to_thread(...)` so FastAPI event loop doesn't freeze.
- **`GET /memory` & `POST /reset-memory`:** View/clear ChromaDB sliding window.
- **`GET /api/stats` & `GET/DELETE /api/history`:** Persistent stats and evaluation audit trail.
- **`GET/PUT /api/policy`:** Read presets/active policy, validate `spatial_weight + temporal_weight == 1.0`, update live.
- **`GET /api/fixtures` & `GET /api/temporal-benchmark`:** Serves real `.jpg` fixtures (`car_on_street.jpg`, `traffic_light.jpg`, `parking_lot.jpg`, `empty_road.jpg`) from `tests/fixtures/` + `TEST_CASES` & `TEMPORAL_SEQUENCE`.
- **Unified SPA Hosting:** Agar `frontend/dist` folder present hai (Docker/production build ke baad), toh `/assets` mount karta hai aur `serve_spa` catch-all route React `index.html` serve karta hai — aur unknown `/api/*` paths pe proper `404` error deta hai!

---

## 5. Frontend React 19 UI — File-by-File Breakdown

- **[`frontend/vite.config.js`](../frontend/vite.config.js):** Tailwind CSS v4 plugin + local dev server (`port 5173`) jo `/api`, `/health`, `/evaluate`, `/memory`, `/reset-memory` ko automatic `http://127.0.0.1:8000` pe proxy karta hai.
- **[`frontend/src/services/api.js`](../frontend/src/services/api.js):** Fetch wrappers for all backend endpoints (relative path in unified build, or `VITE_API_URL` override).
- **[`frontend/src/components/ScoreGauge.jsx`](../frontend/src/components/ScoreGauge.jsx):** Custom animated SVG circular progress gauge (`strokeDasharray` + `strokeDashoffset` math se `0.00–1.00` scores smooth animate hote hain).
- **[`frontend/src/App.jsx`](../frontend/src/App.jsx):**
  - Har 15 seconds pe `/health` poll karta hai; backend band/sleeping ho toh **Cold-Start Alert Banner** + Retry button dikhata hai.
  - Persistent stats cards (`Evaluations`, `Verified Safe`, `Hallucinations Blocked`, `ChromaDB Context Buffer X / 5`) jo page refresh pe `/health` se reload hote hain.
- **5 Interactive Tabs:**
  1. **`SingleFrameTab.jsx`:** Image upload ya 4 preset gallery fixtures, **Auto-Caption with Gemini** button, **Load Factual (Safe)** vs **Load Hallucination (Trap)** presets, Hard Veto Gate alert, Confidence badge, 3 gauges with formula/model labels, aur side-by-side reasoning cards.
  2. **`VideoEvaluatorTab.jsx`:** MP4/WebM upload ya browser `getUserMedia` live webcam. Hidden HTML5 `<canvas>` se current video frame `toDataURL('image/jpeg', 0.85)` capture hota hai. **Sequential `setTimeout` + `inFlightRef` lock** se strictly ek-ke-baad-ek frame evaluate hota hai (zero race condition / rate-limit flood!), video `onEnded` pe auto-stop, new upload pe ChromaDB reset, aur filmstrip timeline feed!
  3. **`MemoryInspectorTab.jsx`:** Live sliding window cards (`#1..#5`), exact raw prompt string jo Groq Temporal Judge ko bheji jaati hai, aur Anti-Memory-Poisoning explainer.
  4. **`BenchmarkTab.jsx`:** 3 modes — **Full Suite (13)**, **Spatial (8)**, **Temporal Seq (5)**. Spatial fixtures se pehle memory isolate/reset hoti hai, jabki Temporal Sequence mein Frames 1→5 continuous memory mein chalte hain (`seq_004` dragon reject hota hai aur `seq_005` cleanly recover karta hai!). Rows click karne par Judge reasoning expand hoti hai, plus **Export JSON** button.
  5. **`AuditPolicyTab.jsx`:** Live Domain Safety Presets + interactive weight/threshold/veto sliders (`PUT /api/policy`), filterable **Persistent Audit Log** (`All / Safe / Blocked / Vetoed`) + **CSV Export**, aur copyable **REST cURL / Python SDK** code + Swagger `/docs` button.

---

## 6. Docker, Cloud Optimization & The Render 512MB OOM Story

*(Interview aur presentation mein real engineering maturity dikhane ka sabse strong part!)*

### Unified Multi-Stage [`Dockerfile`](../Dockerfile)
- **Stage 1 (`node:20-alpine`):** `frontend/` copy karke `npm install && npm run build` chalata hai → optimized static bundle `/frontend/dist` banata hai.
- **Stage 2 (`python:3.10-slim`):** `requirements.txt` install karta hai, backend copy karta hai, aur Stage 1 se sirf compiled `/app/frontend/dist` utha leta hai (final container mein Node.js ya `node_modules` bloat nahi aata!).
- **Dynamic Port:** `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}` — Render jo `$PORT` assign karta hai uspe bind ho jata hai.
- **Why Unified Container?** Separate Vercel (frontend) + Render (backend) ke bajaye ek hi service pe host karne se CORS headaches khatam, single domain URL mila, aur cold-start sync issues zero ho gaye.

### How We Solved the Render Free Tier 512MB OOM Crash
- **Supporting Infra Files:**
  - [`docker-compose.yml`](../docker-compose.yml): Single service `multimodel-guardrail-app`, binds port `8000:8000`, mounts `./chroma_db:/app/chroma_db` volume taaki container restart pe memory persist rahe, aur `.env` inject karta hai.
  - [`render.yaml`](../render.yaml): Render.com Infrastructure-as-Code Blueprint (`runtime: docker`, `plan: free`, `region: oregon`, `LANGCHAIN_TRACING_V2="false"`).
  - [`.gitignore`](../.gitignore) & [`.dockerignore`](../.dockerignore): Secrets (`.env`), virtualenvs (`omniguard/`), `node_modules/`, `frontend/dist/`, aur local `chroma_db/` ko Git aur Docker build context se exclude rakhte hain (so container lean banta hai aur API keys leak nahi hotin).
- **Problem:** Shuru mein `requirements.txt` mein `torch`, `sentence-transformers`, `llama-index`, `llama-index-embeddings-huggingface` (for `BAAI/bge-small-en-v1.5`) aur `streamlit`/`plotly` the. Ye packages container boot hote hi **~700MB–800MB+ RAM** kha lete the → Render Free Tier (hard limit **512MB**) par deploy karte hi `Out of memory (used over 512Mi)` crash!
- **Latency Bug Found Alongside:** Expired LangSmith key ke saath `LANGCHAIN_TRACING_V2="true"` har evaluation pe 403 network retries mein **30–60 seconds** waste kar raha tha.
- **Fix:**
  1. Heavy local PyTorch/HuggingFace embedding stack hataya aur **Google Gemini `text-embedding-004` Cloud API** (+ MD5 deterministic 768-dim fallback) use kiya → **RAM <150MB**!
  2. `LANGCHAIN_TRACING_V2="false"` default kiya [`render.yaml`](../render.yaml) aur `.env` mein.
  3. **Result:** App Render Free Tier (`multimodal-guardrail-1.onrender.com`) par smoothly deploy aur run hua!

---

## 7. Plug-and-Play VLM Middleware: Real World Mein Kaise Lagayein?

Hamara project sirf ek UI dashboard nahi — ye ek **VLM-agnostic Guardrail API** hai. Koi bhi external app (LLaVA, Qwen-VL, GPT-4o, Gemini agent) output generate karne ke baad user ko dikhane se pehle `POST /evaluate` call karti hai:

1. **Self-Correction Retry Loop:** `status == "hallucinated"` aaye toh `spatial_reasoning` / `temporal_reasoning` ko VLM ke next prompt mein feedback dekar correct caption regenerate karao.
2. **Deterministic Safe Fallback:** Autonomous Driving / Medical / Robotics mein `veto_triggered == true` pe unsafe action block karke safe state fallback trigger karo.
3. **Compliance Audit Logging:** Blocked hallucinations automatic audit log mein save aur CSV/JSON export hoti hain.

*(Note: Live codebase single-stream global memory use karta hai; multi-camera production ke liye `EvaluationRequest` mein `session_id` aur API-key auth add karna next scaling step hai — details in [`FUTURE_SCOPE_AND_EVAL_METHODS.md`](./FUTURE_SCOPE_AND_EVAL_METHODS.md).)*

---

## 8. Testing & CLI Tools (`tests/` + Root Scripts)

| File | Purpose | Requires Server / Keys? |
|---|---|---|
| [`tests/test_api_unit.py`](../tests/test_api_unit.py) | Zero-dependency stdlib `unittest` + `TestClient`: Hard Veto Gate, weighted math, policy override, JSON extraction, base64 sanitization, all API endpoints & SPA 404 guard (8 tests pass) | No (Mocked Judges) |
| [`tests/test_unit.py`](../tests/test_unit.py) | Pytest unit suite covering Veto Gate, discrete score maps, `TemporalMemory` mock isolation, and Pydantic validation | No (Needs `pytest`) |
| [`tests/test_dataset.py`](../tests/test_dataset.py) | 4 real `.jpg` scenes (`TEST_CASES`) + 5-frame `TEMPORAL_SEQUENCE` (`seq_001`–`seq_005`) | Dataset module |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | 3-frame live API smoke test against `localhost:8000` | Yes |
| [`tests/test_multimodal.py`](../tests/test_multimodal.py) | Full live accuracy runner with 5s rate-limit pacing | Yes |
| [`run_video_eval.py`](../run_video_eval.py) | CLI tool (`--video sample.mp4 --interval 1.0` or `--webcam 0`) using OpenCV scene-cut detection | Yes (API keys) |
| [`dashboard.py`](../dashboard.py) | Legacy Streamlit + Plotly UI (replaced by React 19 UI for unified Docker deployment) | Yes |

---

## 9. Complete Viva / Presentation Q&A (Sabse Important Sawaal)

1. **Q: Single Judge se kaam kyun nahi chalaya? Dual Judge ki kya zaroorat thi?**
   > Ek akela vision judge sirf current photo dekhta hai (temporal physics nahi jaanta), aur ek akela text judge image pixels nahi dekh sakta. Dual-Judge dono problems ko **parallel (`asyncio.gather`)** solve karta hai bina 2x latency lagaye.

2. **Q: SFS aur TCS score exactly kaise nikalte hain? Kya LLM random numbers guess karta hai?**
   > Nahi. Judges sirf 4 discrete rubric labels (`ACCURATE`..`FABRICATED`, `CONSISTENT`..`IMPOSSIBLE`) choose karte hain, jinhe deterministic lookup tables fixed floats (`0.95`, `0.75`, `0.35`/`0.40`, `0.10`) pe map karti hain.

3. **Q: Hard Spatial Veto Gate kya hai aur formula mein kab override karta hai?**
   > Agar `SFS < veto_threshold` (default `0.50`) aur real Gemini Spatial Judge active hai, toh combined formula ignore hokar frame turant `hallucinated` reject hota hai — taaki high temporal score (`0.95`) ek galat visual frame (`0.35`) ko pass (`0.4*0.35 + 0.6*0.95 = 0.71 >= 0.70`) na kara de!

4. **Q: Anti-Memory-Poisoning kaise kaam karta hai?**
   > `POST /evaluate` mein `memory_manager.add_frame()` tabhi call hota hai jab `eval_result.status == "safe"`. Hallucinated frames memory mein likhe hi nahi jaate, isliye Frame 4 ki galti Frame 5 ko corrupt nahi karti (`Temporal Seq` benchmark iska live proof hai).

5. **Q: Video stream mein duplicate ya out-of-order requests se kaise bache?**
   > Frontend `VideoEvaluatorTab` blind `setInterval` ke bajaye sequential `setTimeout` + `inFlightRef` lock use karta hai, taaki Frame N complete hone ke baad hi Frame N+1 capture/evaluate ho. CLI `VideoEvaluator` mein HSV color histogram correlation (`< 0.55`) se scene-cut detection bhi hai jo camera angle change pe memory reset karta hai.

6. **Q: Render Free Tier (512MB RAM) par itna AI stack kaise chal gaya?**
   > Local PyTorch + `sentence-transformers` + `llama-index` (~700MB+ RAM) hata ke **Gemini Cloud Embeddings (`text-embedding-004`)** + 768-dim MD5 offline fallback use kiya aur unified single-container multi-stage Docker build banaya — footprint `<150MB` ke andar aa gaya.

7. **Q: Agar Gemini ya Groq API rate-limit (`429`) ya `503` de de toh?**
   > Dono judges mein exponential backoff retries (`2s`, `4s`, max 3 attempts) hain, aur agar error aaye toh `judge_warning` field UI banner mein clear error dikhati hai (silent failure nahi hota).

8. **Q: Agar Gemini embedding API fail ya offline ho toh ChromaDB crash kyun nahi hota?**
   > `get_text_embedding()` mein deterministic MD5-hash 768-dim unit-vector fallback hai, isliye ChromaDB ko hamesha valid 768-dim vector milta hai — offline unit tests bhi bina error chalte hain.

9. **Q: Is current evaluation method se bhi better SOTA method kaunsa hai (Future Scope)?**
   > 1) **Atomic Claim Decomposition** (*FActScore/FaithScore* style) — poori caption ek saath check karne ke bajaye har chhota fact alag verify karna; 2) **2-Stage Cascaded Guardrail** — pehle fast local **SigLIP / Grounding DINO + frame-diff cache**, phir uncertain frames pe LLM jury; 3) **Scene-Graph visual memory**; aur 4) **POPE / CHAIR / MMHal-Bench** academic benchmarks + multi-tenant `session_id` & API-key auth.

10. **Q: Kisi real VLM app ke saath ise integrate kaise karenge?**
    > App apni VLM (e.g., LLaVA/GPT-4o) ke output generate karne ke turant baad `{frame_id, image_base64, vlm_text}` ko `POST /evaluate` pe bhejti hai — agar `hallucinated` aaye toh ya toh reasoning ke saath VLM se retry karati hai ya safe fallback return karti hai.
