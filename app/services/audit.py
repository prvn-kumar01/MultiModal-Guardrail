import json
import os
import time
from threading import Lock
from typing import Any, Dict, List
from app.core.config import settings
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.audit")


class AuditStore:
    """Lightweight JSON-backed evaluation audit log & runtime policy store.
    Stores metadata only (never raw base64 images) so memory footprint stays tiny (<1MB)."""

    PRESETS: Dict[str, Dict[str, Any]] = {
        "balanced": {
            "preset_name": "balanced",
            "spatial_weight": 0.4,
            "temporal_weight": 0.6,
            "combined_threshold": 0.7,
            "veto_threshold": 0.5,
            "description": "Default dual-judge balance (general real-time VLM streams).",
        },
        "strict_autonomous": {
            "preset_name": "strict_autonomous",
            "spatial_weight": 0.5,
            "temporal_weight": 0.5,
            "combined_threshold": 0.85,
            "veto_threshold": 0.65,
            "description": "High-assurance profile for autonomous driving & robotics.",
        },
        "medical_clinical": {
            "preset_name": "medical_clinical",
            "spatial_weight": 0.7,
            "temporal_weight": 0.3,
            "combined_threshold": 0.85,
            "veto_threshold": 0.7,
            "description": "Spatial-first profile for radiology & clinical inspection.",
        },
        "permissive": {
            "preset_name": "permissive",
            "spatial_weight": 0.4,
            "temporal_weight": 0.6,
            "combined_threshold": 0.55,
            "veto_threshold": 0.4,
            "description": "Tolerates rapid camera motion and creative captioning.",
        },
    }

    def __init__(self):
        self._lock = Lock()
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self._history_file = os.path.join(settings.chroma_persist_dir, "eval_history.json")
        self._policy: Dict[str, Any] = {
            "preset_name": "balanced",
            "spatial_weight": settings.spatial_weight,
            "temporal_weight": settings.temporal_weight,
            "combined_threshold": settings.combined_threshold,
            "veto_threshold": settings.veto_threshold,
        }
        self._history: List[Dict[str, Any]] = self._load_history()

    def _load_history(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self._history_file):
            return []
        try:
            with open(self._history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data[-settings.max_history_items :]
        except Exception as e:
            logger.warning(f"Could not load eval history: {e}")
        return []

    def _persist_history(self):
        try:
            with open(self._history_file, "w", encoding="utf-8") as f:
                json.dump(self._history[-settings.max_history_items :], f, indent=2)
        except Exception as e:
            logger.warning(f"Could not persist eval history: {e}")

    def record(self, eval_result, vlm_text: str, source: str = "api") -> None:
        entry = {
            "id": f"{int(time.time() * 1000)}_{eval_result.frame_id}",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frame_id": eval_result.frame_id,
            "vlm_text": vlm_text[:300],
            "status": eval_result.status,
            "sfs_score": eval_result.sfs_score,
            "tcs_score": eval_result.tcs_score,
            "combined_score": eval_result.combined_score,
            "veto_triggered": getattr(eval_result, "veto_triggered", False),
            "confidence": getattr(eval_result, "confidence", "high"),
            "threshold_used": getattr(eval_result, "threshold_used", self._policy["combined_threshold"]),
            "processing_time_ms": eval_result.processing_time_ms,
            "spatial_reasoning": eval_result.spatial_reasoning[:300],
            "temporal_reasoning": eval_result.temporal_reasoning[:300],
            "judge_warning": getattr(eval_result, "judge_warning", None),
            "source": source,
        }
        with self._lock:
            self._history.append(entry)
            if len(self._history) > settings.max_history_items:
                self._history = self._history[-settings.max_history_items :]
            self._persist_history()

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(reversed(self._history[-limit:]))

    def clear_history(self) -> None:
        with self._lock:
            self._history = []
            self._persist_history()

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._history)
            safe = sum(1 for item in self._history if item.get("status") == "safe")
            hallucinated = total - safe
            veto_count = sum(1 for item in self._history if item.get("veto_triggered"))
            avg_latency = (
                round(sum(item.get("processing_time_ms", 0) for item in self._history) / total)
                if total > 0
                else 0
            )
            avg_combined = (
                round(sum(item.get("combined_score", 0.0) for item in self._history) / total, 2)
                if total > 0
                else 0.0
            )
            return {
                "total_evaluations": total,
                "safe_count": safe,
                "hallucinated_count": hallucinated,
                "veto_count": veto_count,
                "rejection_rate_pct": round((hallucinated / total) * 100, 1) if total > 0 else 0.0,
                "avg_latency_ms": avg_latency,
                "avg_combined_score": avg_combined,
            }

    def get_policy(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._policy)

    def update_policy(
        self,
        spatial_weight: float,
        temporal_weight: float,
        combined_threshold: float,
        veto_threshold: float,
        preset_name: str = "custom",
    ) -> Dict[str, Any]:
        with self._lock:
            self._policy = {
                "preset_name": preset_name,
                "spatial_weight": round(spatial_weight, 2),
                "temporal_weight": round(temporal_weight, 2),
                "combined_threshold": round(combined_threshold, 2),
                "veto_threshold": round(veto_threshold, 2),
            }
            return dict(self._policy)


audit_store = AuditStore()
