from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
import time
import os
import base64
from app.schemas import EvaluationRequest, EvaluationResponse
from app.core.config import settings
from app.services.memory import memory_manager
from app.services.evaluator import evaluator_service
from app.services.video_evaluator import video_evaluator_service
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.api")

app = FastAPI(
    title="MultiModel-Guardrail API",
    description="Real-Time Multimodal Guardrails & Evals — Dual Judge (Spatial + Temporal)",
    version="2.0.0"
)

# Enable CORS for React frontend (Vercel, Netlify, localhost)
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
        "memory_frames_count": memory_manager.get_frame_count()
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
        "context": memory_manager.get_recent_context(),
        "frames": memory_manager.get_stored_frames()
    }

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_frame(request: EvaluationRequest):
    start_time = time.time()
    logger.info(f"Received evaluation request for frame: {request.frame_id}")

    try:
        # 1. Get recent context from memory
        context = memory_manager.get_recent_context(current_text=request.vlm_text)
        logger.info(f"Retrieved context for frame {request.frame_id}")

        # 2. Evaluate using BOTH judges (Spatial + Temporal) in parallel
        eval_result = await evaluator_service.evaluate(
            frame_id=request.frame_id,
            current_text=request.vlm_text,
            context=context,
            image_base64=request.image_base64
        )

        # 3. Conditional Storage (Only store if safe — prevents memory poisoning)
        if eval_result.status == "safe":
            memory_manager.add_frame(request.frame_id, request.vlm_text)
            logger.info(f"Frame {request.frame_id} → SAFE (SFS={eval_result.sfs_score}, TCS={eval_result.tcs_score}, Combined={eval_result.combined_score}) — Stored in memory.")
        else:
            logger.warning(f"Frame {request.frame_id} → HALLUCINATED (SFS={eval_result.sfs_score}, TCS={eval_result.tcs_score}, Combined={eval_result.combined_score}) — Rejected.")

        # 4. Calculate processing time
        end_time = time.time()
        eval_result.processing_time_ms = int((end_time - start_time) * 1000)

        return eval_result

    except Exception as e:
        logger.error(f"Error processing frame {request.frame_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/fixtures")
async def get_test_fixtures():
    """Returns preset test fixtures with sample images and captions for instant UI testing."""
    from tests.test_dataset import TEST_CASES
    fixtures = []
    for case in TEST_CASES:
        img_path = os.path.join(FIXTURES_DIR, case["image_file"])
        b64_data = ""
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")
        fixtures.append({
            "id": case["frame_id"],
            "image_file": case["image_file"],
            "description": case["description"],
            "correct_text": case["correct_text"],
            "hallucinated_text": case["hallucinated_text"],
            "image_base64": b64_data
        })
    return fixtures


@app.post("/api/caption")
async def generate_caption(payload: dict = Body(...)):
    """Auto-generates a VLM description for an image using Gemini Vision."""
    image_b64 = payload.get("image_base64", "")
    if not image_b64:
        raise HTTPException(status_code=400, detail="image_base64 is required")
    try:
        caption = video_evaluator_service.generate_vlm_caption(image_b64)
        return {"caption": caption}
    except Exception as e:
        logger.error(f"Error generating caption: {e}")
        return {"caption": "A scene with objects in view."}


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
        file_path = os.path.join(frontend_dist, full_path)
        if full_path and os.path.exists(file_path) and os.path.isfile(file_path):
            return FileResponse(file_path)
        return FileResponse(os.path.join(frontend_dist, "index.html"))
