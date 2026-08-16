import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable
from app.core.config import settings
from app.schemas import EvaluationResponse
from app.utils.logger import get_logger

logger = get_logger("temporalshield.evaluator")

# Define the strict system prompt for the Judge
SYSTEM_PROMPT = """
You are TemporalShield, a strict AI Judge designed to detect Temporal Hallucinations in Vision-Language Models (VLMs).
A temporal hallucination occurs when a VLM describes something in the current frame that is physically impossible or highly inconsistent based on the recent past frames.

Your job is to evaluate the 'Current VLM Text' against the 'Recent Frames Context'.

Instructions:
1. Analyze the context of recent frames to understand the recent state of the scene.
2. Read the Current VLM Text.
3. Determine if the objects/actions described in the Current Text are temporally consistent and plausible given the past.
4. Calculate a Temporal Consistency Score (TCS) between 0.0 and 1.0. (1.0 = perfectly consistent/safe, 0.0 = blatant hallucination).
5. Output your evaluation STRICTLY in JSON format matching this schema:
{{
  "status": "safe" | "hallucinated",
  "tcs_score": 0.95,
  "reasoning": "Brief explanation of why it is safe or hallucinated based on the context."
}}

Notes on status:
- Use "safe" if TCS >= 0.7
- Use "hallucinated" if TCS < 0.7

Do NOT output anything other than valid JSON. No markdown formatting, just the raw JSON string.
"""

class EvaluatorService:
    def __init__(self):
        # Check if Groq API key is actually set (not empty or placeholder)
        self._has_valid_key = bool(
            settings.groq_api_key 
            and settings.groq_api_key.strip() 
            and settings.groq_api_key.startswith("gsk_")
        )
        
        if self._has_valid_key:
            # Initialize Groq LLM (llama-3.3-70b-versatile as chosen)
            self.llm = ChatGroq(
                temperature=0.0,
                model_name="llama-3.3-70b-versatile",
                api_key=settings.groq_api_key,
            )
            
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", SYSTEM_PROMPT),
                ("human", "Recent Frames Context:\n{context}\n\nCurrent VLM Text (Frame: {frame_id}):\n{current_text}")
            ])
            logger.info("EvaluatorService initialized with Groq API.")
        else:
            self.llm = None
            self.prompt = None
            logger.warning("Groq API Key not set or invalid. Evaluator will return mock responses.")

    @traceable(run_type="chain", name="temporalshield_evaluator")
    async def evaluate(self, frame_id: str, current_text: str, context: str) -> EvaluationResponse:
        """Evaluates the current frame's text against the historical context."""
        
        if not self._has_valid_key:
            logger.warning("Returning mock evaluation (no valid Groq API key).")
            return EvaluationResponse(
                frame_id=frame_id,
                status="safe",
                tcs_score=1.0,
                reasoning="Mock reasoning because GROQ API key is missing or invalid.",
            )

        # Force JSON response from Groq
        chain = self.prompt | self.llm.bind(response_format={"type": "json_object"})
        
        try:
            response = await chain.ainvoke({
                "context": context,
                "frame_id": frame_id,
                "current_text": current_text
            })
            
            # Parse JSON response
            result_dict = json.loads(response.content)
            
            return EvaluationResponse(
                frame_id=frame_id,
                status=result_dict.get("status", "hallucinated"),
                tcs_score=float(result_dict.get("tcs_score", 0.0)),
                reasoning=result_dict.get("reasoning", "Failed to parse reasoning from LLM."),
            )
        except Exception as e:
            logger.error(f"Error during Groq evaluation: {e}")
            # Fail safe fallback
            return EvaluationResponse(
                frame_id=frame_id,
                status="hallucinated",
                tcs_score=0.0,
                reasoning=f"Error evaluating: {str(e)}",
            )

evaluator_service = EvaluatorService()
