from fastapi import FastAPI, HTTPException, Body, Query
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import time
import os
import base64
from app.schemas import EvaluationRequest, EvaluationResponse, GuardrailPolicyUpdate
from app.core.config import settings
from app.services.memory import memory_manager
from app.services.evaluator import evaluator_service
from app.services.video_evaluator import video_evaluator_service
from app.services.audit import audit_store
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.api")

app = FastAPI(
    title="MultiModel-Guardrail API",
    description="Real-Time Multimodal Guardrails & Evals — Dual Judge (Spatial + Temporal)",
    version="2.0.0",
)

# Enable CORS for React frontend / external integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "project": "MultiModel-Guardrail",
        "version": "2.0.0",
        "judges": {
            "spatial": settings.gemini_vision_model,
            "temporal": settings.groq_text_model,
        },
        "memory_frames_count": memory_manager.get_frame_count(),
        "max_window_size": settings.max_window_size,
        "policy": audit_store.get_policy(),
        "stats": audit_store.get_stats(),
    }


@app.post("/reset-memory")
async def reset_memory():
    """Resets the ChromaDB sliding window memory."""
    memory_manager.clear_memory()
    logger.info("Memory reset via API endpoint.")
    return {"status": "success", "message": "Temporal memory cleared successfully."}


@app.get("/memory")
async def get_memory_state():
    """Returns the current temporal memory context and stored frames."""
    return {
        "count": memory_manager.get_frame_count(),
        "max_window_size": settings.max_window_size,
        "context": memory_manager.get_recent_context(),
        "frames": memory_manager.get_stored_frames(),
    }


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_frame(request: EvaluationRequest):
    start_time = time.time()
    logger.info(f"Received evaluation request for frame: {request.frame_id}")

    try:
        # 1. Get recent context from memory
        context = memory_manager.get_recent_context(current_text=request.vlm_text)
        logger.info(f"Retrieved context for frame {request.frame_id}")

        # 2. Evaluate using BOTH judges (Spatial + Temporal) in parallel under active policy
        active_policy = audit_store.get_policy()
        eval_result = await evaluator_service.evaluate(
            frame_id=request.frame_id,
            current_text=request.vlm_text,
            context=context,
            image_base64=request.image_base64,
            policy=active_policy,
        )

        # 3. Conditional Storage (Only store if safe — prevents memory poisoning)
        if eval_result.status == "safe":
            memory_manager.add_frame(request.frame_id, request.vlm_text)
            logger.info(
                f"Frame {request.frame_id} -> SAFE (SFS={eval_result.sfs_score}, "
                f"TCS={eval_result.tcs_score}, Combined={eval_result.combined_score}) — Stored in memory."
            )
        else:
            logger.warning(
                f"Frame {request.frame_id} -> HALLUCINATED (SFS={eval_result.sfs_score}, "
                f"TCS={eval_result.tcs_score}, Combined={eval_result.combined_score}) — Rejected."
            )

        # 4. Record latency and persist lightweight audit entry
        eval_result.processing_time_ms = int((time.time() - start_time) * 1000)
        audit_store.record(eval_result, vlm_text=request.vlm_text)

        return eval_result

    except Exception as e:
        logger.error(f"Error processing frame {request.frame_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_eval_stats():
    """Returns persistent guardrail evaluation statistics and active policy."""
    return {
        **audit_store.get_stats(),
        "memory_frames_count": memory_manager.get_frame_count(),
        "max_window_size": settings.max_window_size,
        "policy": audit_store.get_policy(),
    }


@app.get("/api/history")
async def get_eval_history(limit: int = Query(default=50, ge=1, le=200)):
    """Returns recent evaluation audit trail entries (newest first)."""
    return {
        "items": audit_store.get_history(limit=limit),
        "stats": audit_store.get_stats(),
    }


@app.delete("/api/history")
async def clear_eval_history():
    """Clears the persistent evaluation audit trail."""
    audit_store.clear_history()
    return {"status": "success", "message": "Audit history cleared."}


@app.get("/api/policy")
async def get_guardrail_policy():
    """Returns active scoring weights, thresholds, and available domain presets."""
    return {
        "active": audit_store.get_policy(),
        "presets": audit_store.PRESETS,
    }


@app.put("/api/policy")
async def update_guardrail_policy(payload: GuardrailPolicyUpdate):
    """Updates guardrail scoring weights and threshold at runtime."""
    weight_sum = round(payload.spatial_weight + payload.temporal_weight, 2)
    if abs(weight_sum - 1.0) > 0.02:
        raise HTTPException(
            status_code=400,
            detail=f"spatial_weight + temporal_weight must equal 1.0 (got {weight_sum}).",
        )
    updated = audit_store.update_policy(
        spatial_weight=payload.spatial_weight,
        temporal_weight=payload.temporal_weight,
        combined_threshold=payload.combined_threshold,
        veto_threshold=payload.veto_threshold,
        preset_name=payload.preset_name or "custom",
    )
    logger.info(f"Guardrail policy updated: {updated}")
    return {"status": "success", "policy": updated}


@app.get("/api/fixtures")
async def get_test_fixtures():
    """Returns preset spatial fixtures AND temporal sequence with sample images."""
    from tests.test_dataset import TEST_CASES, TEMPORAL_SEQUENCE

    def encode_img(filename: str) -> str:
        img_path = os.path.join(FIXTURES_DIR, filename)
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        return ""

    fixtures = []
    for case in TEST_CASES:
        fixtures.append({
            "id": case["frame_id"],
            "image_file": case["image_file"],
            "description": case["description"],
            "correct_text": case["correct_text"],
            "hallucinated_text": case["hallucinated_text"],
            "image_base64": encode_img(case["image_file"]),
        })
    return fixtures


@app.get("/api/temporal-benchmark")
async def get_temporal_benchmark():
    """Returns the sequential temporal test dataset for multi-frame benchmark execution."""
    from tests.test_dataset import TEMPORAL_SEQUENCE

    sequence = []
    for step in TEMPORAL_SEQUENCE:
        img_path = os.path.join(FIXTURES_DIR, step["image_file"])
        b64_data = ""
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")
        sequence.append({
            "frame_id": step["frame_id"],
            "image_file": step["image_file"],
            "vlm_text": step["vlm_text"],
            "expected_status": step["expected_status"],
            "description": step["description"],
            "image_base64": b64_data,
        })
    return sequence


@app.post("/api/caption")
async def generate_caption(payload: dict = Body(...)):
    """Auto-generates a VLM description for an image using Gemini Vision (non-blocking)."""
    image_b64 = (payload.get("image_base64") or "").strip()
    if image_b64.startswith("data:") and "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1].strip()
    if not image_b64:
        raise HTTPException(status_code=400, detail="image_base64 is required")
    try:
        caption = await asyncio.to_thread(video_evaluator_service.generate_vlm_caption, image_b64)
        return {"caption": caption}
    except Exception as e:
        logger.error(f"Error generating caption: {e}")
        raise HTTPException(status_code=503, detail=str(e))


# ─────────────────────────────────────────────────────────────
#  SERVE REACT FRONTEND (Unified Full-Stack Deployment)
# ─────────────────────────────────────────────────────────────
frontend_dist = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist")
if os.path.exists(frontend_dist):
    from fastapi.staticfiles import StaticFiles
    from starlette.responses import FileResponse

    assets_dir = os.path.join(frontend_dist, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path in {"health", "evaluate", "memory", "reset-memory"}:
            raise HTTPException(status_code=404, detail="Endpoint not found")
        file_path = os.path.join(frontend_dist, full_path)
        if full_path and os.path.exists(file_path) and os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(frontend_dist, "index.html"))
