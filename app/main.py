from fastapi import FastAPI, HTTPException
import time
from app.schemas import EvaluationRequest, EvaluationResponse
from app.core.config import settings
from app.services.memory import memory_manager
from app.services.evaluator import evaluator_service
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.api")

app = FastAPI(
    title="MultiModel-Guardrail API",
    description="Real-Time Multimodal Guardrails & Evals — Dual Judge (Spatial + Temporal)",
    version="2.0.0"
)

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
