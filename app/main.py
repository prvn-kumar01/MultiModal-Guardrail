from fastapi import FastAPI, HTTPException
import time
from app.schemas import EvaluationRequest, EvaluationResponse
from app.core.config import settings
from app.services.memory import memory_manager
from app.services.evaluator import evaluator_service
from app.utils.logger import get_logger

logger = get_logger("temporalshield.api")

app = FastAPI(
    title="TemporalShield API",
    description="Real-Time Multimodal Guardrails & Evals",
    version="1.0.0"
)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "project": "TemporalShield"}

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_frame(request: EvaluationRequest):
    start_time = time.time()
    logger.info(f"Received evaluation request for frame: {request.frame_id}")
    
    try:
        # 1. Get recent context from memory
        context = memory_manager.get_recent_context()
        logger.info(f"Retrieved context for frame {request.frame_id}")
        
        # 2. Evaluate using Groq LLM Judge
        eval_result = await evaluator_service.evaluate(
            frame_id=request.frame_id,
            current_text=request.vlm_text,
            context=context
        )
        
        # 3. Conditional Storage (Only store if safe)
        if eval_result.status == "safe":
            memory_manager.add_frame(request.frame_id, request.vlm_text)
            logger.info(f"Frame {request.frame_id} evaluated as SAFE and stored in memory.")
        else:
            logger.warning(f"Frame {request.frame_id} evaluated as HALLUCINATED. Not storing.")
            
        # 4. Calculate processing time
        end_time = time.time()
        eval_result.processing_time_ms = int((end_time - start_time) * 1000)
        
        return eval_result
        
    except Exception as e:
        logger.error(f"Error processing frame {request.frame_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
