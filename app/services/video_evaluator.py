import cv2
import base64
import time
import asyncio
from typing import Generator, Optional, Dict, Any, Callable
from app.services.evaluator import evaluator_service, generate_gemini_with_fallback, build_gemini_client
from app.services.memory import memory_manager
from app.utils.logger import get_logger
from app.core.config import settings
from google import genai
from google.genai import types

logger = get_logger("multimodel_guardrail.video_evaluator")

class VideoEvaluator:
    """
    Real-Time Video Stream Ingestion & Dual-Judge Evaluation Engine.
    Handles frame extraction, scene-cut detection, VLM captioning, and guardrail evaluation.
    """

    def __init__(self):
        self.gemini_client = None
        if settings.gemini_api_key:
            try:
                self.gemini_client = build_gemini_client(settings.gemini_api_key)
            except Exception as e:
                logger.warning(f"Could not initialize Gemini Client for video captioning: {e}")

    @staticmethod
    def frame_to_base64(frame) -> str:
        """Converts OpenCV BGR image frame to Base64 JPEG."""
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode('utf-8')

    @staticmethod
    def calculate_hist(frame):
        """Calculates color histogram for scene-cut detection."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    @staticmethod
    def is_scene_cut(hist1, hist2, threshold: float = 0.55) -> bool:
        """Determines if there is a significant scene transition between two frames."""
        if hist1 is None or hist2 is None:
            return False
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return correlation < threshold

    def generate_vlm_caption(self, frame_b64: str, prompt: str = "Describe what is happening in this video frame in one concise factual sentence.") -> str:
        """Generates real-time caption using Vision model with automatic 503/429 fallback."""
        if not self.gemini_client:
            return "A scene with objects in motion."

        try:
            clean_b64 = frame_b64.split(",", 1)[1] if frame_b64.startswith("data:") and "," in frame_b64 else frame_b64
            img_bytes = base64.b64decode(clean_b64)
            part = types.Part.from_bytes(data=img_bytes, mime_type='image/jpeg')
            response = generate_gemini_with_fallback(
                self.gemini_client,
                settings.gemini_vision_model,
                [part, prompt],
            )
            return response.text.strip() if response.text else "Unable to describe frame."
        except Exception as e:
            logger.error(f"VLM Captioning error: {e}")
            raise RuntimeError(f"VLM Captioning error: {e}") from e

    async def process_video_frame(
        self,
        frame_id: str,
        frame_b64: str,
        vlm_text: str,
        is_scene_changed: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluates a single video frame through the MultiModel-Guardrail Guardrail.
        Resets temporal memory if a scene change occurred.
        """
        if is_scene_changed:
            logger.info(f"Scene change detected at {frame_id}. Resetting temporal context buffer.")
            memory_manager.clear_memory()

        # 1. Fetch temporal context
        context = memory_manager.get_recent_context(current_text=vlm_text)

        # 2. Evaluate using Dual Judges (Spatial + Temporal)
        eval_result = await evaluator_service.evaluate(
            frame_id=frame_id,
            current_text=vlm_text,
            context=context,
            image_base64=frame_b64
        )

        # 3. Conditional memory storage (Only store if SAFE)
        if eval_result.status == "safe":
            memory_manager.add_frame(frame_id, vlm_text)
            logger.info(f"[{frame_id}] SAFE -> Stored in memory.")
        else:
            logger.warning(f"[{frame_id}] HALLUCINATED -> Rejected from memory.")

        return {
            "frame_id": frame_id,
            "vlm_text": vlm_text,
            "status": eval_result.status,
            "sfs_score": eval_result.sfs_score,
            "tcs_score": eval_result.tcs_score,
            "combined_score": eval_result.combined_score,
            "spatial_reasoning": eval_result.spatial_reasoning,
            "temporal_reasoning": eval_result.temporal_reasoning,
            "is_scene_cut": is_scene_changed,
            "memory_context_size": memory_manager.get_frame_count()
        }

    async def evaluate_video_file(
        self,
        video_path: str,
        sample_interval_sec: float = 1.0,
        max_frames: Optional[int] = None,
        on_frame_processed: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> list:
        """
        Iterates over a video file or stream, extracts frames, generates/evaluates captions,
        and returns a complete evaluation report.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_step = max(1, int(fps * sample_interval_sec))
        
        results = []
        prev_hist = None
        frame_idx = 0
        processed_count = 0

        # Reset memory for fresh video session
        memory_manager.clear_memory()

        logger.info(f"Starting real-time video evaluation for {video_path} (FPS: {fps}, Step: every {frame_step} frames)")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                frame_id = f"frame_{frame_idx:05d}"
                curr_hist = self.calculate_hist(frame)
                
                # Check for scene cut
                scene_cut = False
                if prev_hist is not None:
                    scene_cut = self.is_scene_cut(prev_hist, curr_hist)

                prev_hist = curr_hist
                frame_b64 = self.frame_to_base64(frame)

                # Generate VLM caption
                try:
                    vlm_text = self.generate_vlm_caption(frame_b64)
                except Exception as cap_err:
                    logger.error(f"Skipping frame {frame_id} due to captioning failure: {cap_err}")
                    frame_idx += 1
                    continue

                # Run Guardrail
                frame_result = await self.process_video_frame(
                    frame_id=frame_id,
                    frame_b64=frame_b64,
                    vlm_text=vlm_text,
                    is_scene_changed=scene_cut
                )
                
                results.append(frame_result)
                if on_frame_processed:
                    on_frame_processed(frame_result)

                processed_count += 1
                if max_frames and processed_count >= max_frames:
                    break

            frame_idx += 1

        cap.release()
        logger.info(f"Video evaluation completed. Processed {processed_count} frames.")
        return results

video_evaluator_service = VideoEvaluator()
