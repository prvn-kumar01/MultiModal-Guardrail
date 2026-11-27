import json
import asyncio
import base64
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from google import genai
from google.genai import types
from app.core.config import settings
from app.schemas import EvaluationResponse
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.evaluator")

def _extract_json(content: str) -> str:
    """Extracts JSON object from markdown code blocks or surrounding prose."""
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)
    brace_match = re.search(r"\{.*\}", content, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return content.strip()


def _compute_confidence(combined: float, threshold: float, veto_triggered: bool) -> str:
    """Computes human-friendly decision confidence based on margin from threshold."""
    if veto_triggered:
        return "high"
    distance = abs(combined - threshold)
    if distance >= 0.18:
        return "high"
    if distance >= 0.08:
        return "medium"
    return "low"


FALLBACK_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
)
_active_gemini_model: str | None = None


def build_gemini_client(api_key: str, timeout_ms: int = 15000):
    """Creates a genai.Client with bounded timeout & single attempt per candidate so fallbacks stay fast."""
    retry_cls = getattr(types, "HttpRetryOptions", None)
    if retry_cls is not None:
        http_opts = types.HttpOptions(timeout=timeout_ms, retry_options=retry_cls(attempts=1))
    else:
        http_opts = types.HttpOptions(timeout=timeout_ms)
    return genai.Client(api_key=api_key, http_options=http_opts)


def generate_gemini_with_fallback(client, primary_model: str, contents: list):
    """Calls Gemini generate_content with automatic fallback on 503/504/429/404 spikes."""
    global _active_gemini_model
    import time

    preferred = _active_gemini_model or primary_model
    candidates = []
    for m in (preferred, primary_model, *FALLBACK_GEMINI_MODELS):
        if m and m not in candidates:
            candidates.append(m)

    last_err = None
    for idx, model_name in enumerate(candidates):
        try:
            res = client.models.generate_content(model=model_name, contents=contents)
            if model_name != primary_model:
                _active_gemini_model = model_name
            return res
        except Exception as ex:
            last_err = ex
            msg = str(ex)
            transient = any(
                code in msg
                for code in ("503", "504", "429", "404", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "NOT_FOUND")
            )
            if transient and idx < len(candidates) - 1:
                logger.warning(f"Gemini model '{model_name}' failed ({msg[:90]}). Falling back to '{candidates[idx + 1]}'...")
                continue
            if transient and idx == len(candidates) - 1:
                logger.warning(f"Last Gemini fallback '{model_name}' hit transient error. Retrying once in 2s...")
                time.sleep(2)
                return client.models.generate_content(model=model_name, contents=contents)
            raise
    raise last_err

# ─────────────────────────────────────────────────────────────
#  TEMPORAL JUDGE — Text-only, compares against sliding window
# ─────────────────────────────────────────────────────────────
TEMPORAL_SYSTEM_PROMPT = """
You are MultiModel-Guardrail's Temporal Judge. Your job is to detect Temporal Hallucinations.
A temporal hallucination occurs when a VLM describes something in the current frame that is physically impossible or highly inconsistent based on the recent past frames.

Instructions:
1. Analyze the context of recent frames to understand the recent state of the scene.
2. Read the Current VLM Text.
3. Determine if the objects/actions described are temporally consistent and plausible given the past.
4. Rate the temporal consistency using EXACTLY one of these categories:
   - "CONSISTENT": No contradictions with recent history, logically follows previous frames.
   - "MINOR_DEVIATION": Small differences but still plausible given camera movement or time passing.
   - "INCONSISTENT": Clear contradiction with recent frames (e.g., object appeared/disappeared impossibly fast).
   - "IMPOSSIBLE": Physically impossible given recent context (e.g., car teleported, person materialized from nothing).

5. Output your evaluation STRICTLY in JSON format:
{{
  "rating": "CONSISTENT",
  "reasoning": "Brief explanation of temporal consistency assessment."
}}

Do NOT output anything other than valid JSON. No markdown formatting, just the raw JSON string.
"""

# ─────────────────────────────────────────────────────────────
#  SPATIAL JUDGE — Vision model, verifies text matches image
# ─────────────────────────────────────────────────────────────
SPATIAL_SYSTEM_PROMPT = """
You are MultiModel-Guardrail's Spatial Faithfulness Judge. Your job is to verify whether a text description accurately matches the content of an image.

Instructions:
1. Carefully examine the provided image.
2. Read the VLM Text description.
3. Determine if the text accurately describes what is ACTUALLY visible in the image.
4. Rate the spatial faithfulness using EXACTLY one of these categories:
   - "ACCURATE": Every major detail in the text is visible in the image.
   - "MOSTLY_ACCURATE": Text mostly matches, minor details may differ (e.g., slight color or count variation).
   - "INACCURATE": Text contains objects, actions, or details NOT present in the image.
   - "FABRICATED": Text is completely made up and has no relation to the image content.

5. Output your evaluation STRICTLY in JSON format:
{{
  "rating": "ACCURATE",
  "reasoning": "Brief explanation of why the text does or does not match the image."
}}

Focus on: objects present, their colors, positions, actions, and spatial relationships.
Do NOT output anything other than valid JSON. No markdown formatting, just the raw JSON string.
"""

# ─────────────────────────────────────────────────────────────
#  SCORE MAPPINGS — Discrete categories → deterministic scores
#  LLMs are much better at choosing categories than guessing
#  float numbers. We map categories to fixed scores to remove
#  non-determinism from the evaluation pipeline.
# ─────────────────────────────────────────────────────────────
TEMPORAL_SCORE_MAP = {
    "CONSISTENT": 0.95,
    "MINOR_DEVIATION": 0.75,
    "INCONSISTENT": 0.40,
    "IMPOSSIBLE": 0.10,
}

SPATIAL_SCORE_MAP = {
    "ACCURATE": 0.95,
    "MOSTLY_ACCURATE": 0.75,
    "INACCURATE": 0.35,
    "FABRICATED": 0.10,
}


class EvaluatorService:
    def __init__(self):
        # Check if Groq API key is actually set (not empty or placeholder)
        self._has_groq_key = bool(
            settings.groq_api_key
            and settings.groq_api_key.strip()
            and settings.groq_api_key.startswith("gsk_")
        )
        self._has_gemini_key = bool(
            settings.gemini_api_key
            and settings.gemini_api_key.strip()
        )

        if self._has_groq_key:
            # ── Temporal Judge (Text-only, fast) ──
            self.temporal_llm = ChatGroq(
                temperature=0.0,
                model_name=settings.groq_text_model,
                api_key=settings.groq_api_key,
            )
            self.temporal_prompt = ChatPromptTemplate.from_messages([
                ("system", TEMPORAL_SYSTEM_PROMPT),
                ("human", "Recent Frames Context:\n{context}\n\nCurrent VLM Text (Frame: {frame_id}):\n{current_text}")
            ])
        else:
            self.temporal_llm = None
            self.temporal_prompt = None
            
        if self._has_gemini_key:
            # ── Spatial Judge (Vision model) ──
            self.gemini_client = build_gemini_client(settings.gemini_api_key)
        else:
            self.gemini_client = None

        logger.info(
            f"EvaluatorService initialized — "
            f"Temporal: {settings.groq_text_model if self._has_groq_key else 'None'}, "
            f"Spatial: {settings.gemini_vision_model if self._has_gemini_key else 'None'}"
        )

    # ─────────────────────────────────────────────────────
    #  TEMPORAL EVALUATION (text-only, same as before)
    # ─────────────────────────────────────────────────────
    @traceable(run_type="chain", name="temporal_judge")
    async def _evaluate_temporal(self, frame_id: str, current_text: str, context: str) -> dict:
        """Evaluates temporal consistency of VLM text against recent frame history."""
        if not self._has_groq_key:
            return {"tcs_score": 1.0, "reasoning": "Mock: GROQ API key missing."}
            
        chain = self.temporal_prompt | self.temporal_llm.bind(response_format={"type": "json_object"})

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await chain.ainvoke({
                    "context": context,
                    "frame_id": frame_id,
                    "current_text": current_text
                })
                result = json.loads(_extract_json(response.content))
                rating = result.get("rating", "INCONSISTENT").upper().strip()
                score = TEMPORAL_SCORE_MAP.get(rating, 0.40)
                return {
                    "tcs_score": score,
                    "reasoning": f"[{rating}] {result.get('reasoning', 'No reasoning provided.')}"
                }
            except Exception as e:
                if attempt < max_retries - 1 and ("429" in str(e) or "503" in str(e) or "rate" in str(e).lower()):
                    logger.warning(f"Temporal eval retry {attempt+1}/{max_retries}: {e}")
                    await asyncio.sleep(2 ** (attempt + 1))
                else:
                    logger.error(f"Temporal evaluation error: {e}")
                    return {"tcs_score": 0.0, "reasoning": f"Temporal eval error: {str(e)}", "error": str(e)}
        
        return {"tcs_score": 0.0, "reasoning": "Temporal eval failed after all retries.", "error": "Temporal judge retries exhausted"}

    # ─────────────────────────────────────────────────────
    #  SPATIAL EVALUATION (vision model — NEW)
    # ─────────────────────────────────────────────────────
    @traceable(run_type="chain", name="spatial_judge")
    async def _evaluate_spatial(self, frame_id: str, vlm_text: str, image_base64: str) -> dict:
        """Evaluates spatial faithfulness — does the text match what's in the image?"""
        if not self._has_gemini_key:
            return {"sfs_score": 1.0, "reasoning": "Mock: GEMINI API key missing."}

        try:
            clean_b64 = image_base64.split(",", 1)[1] if image_base64.startswith("data:") and "," in image_base64 else image_base64
            img_bytes = base64.b64decode(clean_b64)
            part = types.Part.from_bytes(data=img_bytes, mime_type='image/jpeg')
            
            prompt = f"{SPATIAL_SYSTEM_PROMPT}\n\nVLM Text to verify (Frame: {frame_id}):\n\"{vlm_text}\""

            def call_gemini():
                return generate_gemini_with_fallback(
                    self.gemini_client,
                    settings.gemini_vision_model,
                    [part, prompt],
                )
            
            response = await asyncio.to_thread(call_gemini)
            result = json.loads(_extract_json(response.text))
            rating = result.get("rating", "INACCURATE").upper().strip()
            score = SPATIAL_SCORE_MAP.get(rating, 0.35)
            return {
                "sfs_score": score,
                "reasoning": f"[{rating}] {result.get('reasoning', 'No reasoning provided.')}"
            }
        except Exception as e:
            logger.error(f"Spatial evaluation error: {e}")
            return {"sfs_score": 0.0, "reasoning": f"Spatial eval error: {str(e)}", "error": str(e)}

    # ─────────────────────────────────────────────────────
    #  COMBINED EVALUATION (runs both judges in parallel)
    # ─────────────────────────────────────────────────────
    @traceable(run_type="chain", name="multimodel_guardrail_evaluator")
    async def evaluate(
        self,
        frame_id: str,
        current_text: str,
        context: str,
        image_base64: str,
        policy: dict = None,
    ) -> EvaluationResponse:
        """Runs both Spatial and Temporal judges in parallel and combines scores."""
        active_policy = policy or {}
        spatial_weight = active_policy.get("spatial_weight", settings.spatial_weight)
        temporal_weight = active_policy.get("temporal_weight", settings.temporal_weight)
        combined_threshold = active_policy.get("combined_threshold", settings.combined_threshold)
        veto_threshold = active_policy.get("veto_threshold", settings.veto_threshold)

        if not self._has_groq_key and not self._has_gemini_key:
            logger.warning("Returning mock evaluation (no valid API keys).")
            return EvaluationResponse(
                frame_id=frame_id,
                status="safe",
                sfs_score=1.0,
                tcs_score=1.0,
                combined_score=1.0,
                spatial_reasoning="Mock: GROQ API key is missing or invalid.",
                temporal_reasoning="Mock: GROQ API key is missing or invalid.",
                veto_triggered=False,
                confidence="high",
                threshold_used=combined_threshold,
            )

        # Run both judges concurrently for speed
        temporal_task = self._evaluate_temporal(frame_id, current_text, context)
        spatial_task = self._evaluate_spatial(frame_id, current_text, image_base64)

        temporal_result, spatial_result = await asyncio.gather(
            temporal_task, spatial_task
        )

        # Collect any upstream API warnings cleanly
        warnings = [w for w in (spatial_result.get("error"), temporal_result.get("error")) if w]
        judge_warning = " | ".join(warnings) if warnings else None

        # Calculate combined score
        tcs = temporal_result["tcs_score"]
        sfs = spatial_result["sfs_score"]

        # ── HARD VETO GATE ──
        # If spatial score is critically low (< veto_threshold), reject immediately regardless of TCS.
        # Only applies when we have a real spatial judge (not mock mode).
        veto_triggered = bool(self._has_gemini_key and sfs < veto_threshold)
        if veto_triggered:
            combined = sfs  # Override combined to reflect spatial failure
            status = "hallucinated"
            logger.warning(f"VETO GATE TRIGGERED for {frame_id}: SFS={sfs} < {veto_threshold} -> Immediate rejection.")
        else:
            combined = (spatial_weight * sfs) + (temporal_weight * tcs)
            status = "safe" if combined >= combined_threshold else "hallucinated"

        confidence = _compute_confidence(combined, combined_threshold, veto_triggered)

        return EvaluationResponse(
            frame_id=frame_id,
            status=status,
            sfs_score=round(sfs, 2),
            tcs_score=round(tcs, 2),
            combined_score=round(combined, 2),
            spatial_reasoning=spatial_result["reasoning"],
            temporal_reasoning=temporal_result["reasoning"],
            veto_triggered=veto_triggered,
            confidence=confidence,
            threshold_used=round(combined_threshold, 2),
            judge_warning=judge_warning,
        )


evaluator_service = EvaluatorService()
