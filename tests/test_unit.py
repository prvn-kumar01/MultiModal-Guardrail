"""
MultiModel-Guardrail Unit Tests — No running server needed.

Tests the core evaluation logic:
- Hard Veto Gate (SFS < 0.5 = instant reject)
- Discrete category scoring (deterministic scores)
- Scoring formula correctness
- Memory context (chronological + semantic)

Usage:
    pytest tests/test_unit.py -v
"""

import pytest
import asyncio
import json
from unittest.mock import AsyncMock, patch, MagicMock

pytestmark = pytest.mark.asyncio


# ─────────────────────────────────────────────────
#  Test: Hard Veto Gate
# ─────────────────────────────────────────────────

class TestVetoGate:
    """Tests that the Hard Veto Gate correctly rejects frames with low spatial scores."""

    @pytest.mark.asyncio
    async def test_low_spatial_high_temporal_is_hallucinated(self):
        """SFS < 0.5 should ALWAYS be hallucinated, even if TCS is perfect (0.95)."""
        from app.services.evaluator import EvaluatorService, SPATIAL_SCORE_MAP, TEMPORAL_SCORE_MAP

        service = EvaluatorService()
        # Mock both judges
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(return_value={
            "sfs_score": SPATIAL_SCORE_MAP["FABRICATED"],  # 0.10 — very low
            "reasoning": "[FABRICATED] Text is completely made up."
        })
        service._evaluate_temporal = AsyncMock(return_value={
            "tcs_score": TEMPORAL_SCORE_MAP["CONSISTENT"],  # 0.95 — perfect
            "reasoning": "[CONSISTENT] Text is consistent with history."
        })

        result = await service.evaluate("test_1", "A dragon is flying", "some context", "fake_base64")
        
        assert result.status == "hallucinated", \
            f"Expected HALLUCINATED but got {result.status} (SFS={result.sfs_score}, Combined={result.combined_score})"
        assert result.sfs_score == 0.10
        assert result.combined_score == 0.10  # Veto gate overrides combined to SFS value

    @pytest.mark.asyncio
    async def test_high_spatial_low_temporal_uses_formula(self):
        """When SFS >= 0.5, normal weighted formula should be used (no veto)."""
        from app.services.evaluator import EvaluatorService, SPATIAL_SCORE_MAP, TEMPORAL_SCORE_MAP

        service = EvaluatorService()
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(return_value={
            "sfs_score": SPATIAL_SCORE_MAP["ACCURATE"],  # 0.95
            "reasoning": "[ACCURATE] Text matches image."
        })
        service._evaluate_temporal = AsyncMock(return_value={
            "tcs_score": TEMPORAL_SCORE_MAP["INCONSISTENT"],  # 0.40
            "reasoning": "[INCONSISTENT] Contradicts recent frames."
        })

        result = await service.evaluate("test_2", "text", "context", "base64")
        
        # combined = 0.4 * 0.95 + 0.6 * 0.40 = 0.38 + 0.24 = 0.62
        assert result.combined_score == round(0.4 * 0.95 + 0.6 * 0.40, 2)
        assert result.status == "hallucinated"  # 0.62 < 0.7 threshold

    @pytest.mark.asyncio
    async def test_both_high_is_safe(self):
        """Both judges scoring high should result in SAFE."""
        from app.services.evaluator import EvaluatorService, SPATIAL_SCORE_MAP, TEMPORAL_SCORE_MAP

        service = EvaluatorService()
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(return_value={
            "sfs_score": SPATIAL_SCORE_MAP["ACCURATE"],  # 0.95
            "reasoning": "[ACCURATE] Matches."
        })
        service._evaluate_temporal = AsyncMock(return_value={
            "tcs_score": TEMPORAL_SCORE_MAP["CONSISTENT"],  # 0.95
            "reasoning": "[CONSISTENT] Consistent."
        })

        result = await service.evaluate("test_3", "text", "context", "base64")
        
        # combined = 0.4 * 0.95 + 0.6 * 0.95 = 0.95
        assert result.status == "safe"
        assert result.combined_score == 0.95

    @pytest.mark.asyncio
    async def test_veto_not_applied_without_gemini_key(self):
        """Veto gate should NOT apply when Gemini key is missing (mock mode)."""
        from app.services.evaluator import EvaluatorService

        service = EvaluatorService()
        service._has_gemini_key = False  # No Gemini key
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(return_value={
            "sfs_score": 0.10,  # Very low, but no Gemini key
            "reasoning": "Mock: no key"
        })
        service._evaluate_temporal = AsyncMock(return_value={
            "tcs_score": 0.95,
            "reasoning": "Consistent"
        })

        result = await service.evaluate("test_4", "text", "context", "base64")
        
        # Veto NOT applied → normal formula: 0.4*0.10 + 0.6*0.95 = 0.04 + 0.57 = 0.61
        assert result.combined_score == round(0.4 * 0.10 + 0.6 * 0.95, 2)


# ─────────────────────────────────────────────────
#  Test: Discrete Score Mappings
# ─────────────────────────────────────────────────

class TestScoreMappings:
    """Tests that discrete categories map to correct deterministic scores."""

    def test_temporal_score_map_values(self):
        from app.services.evaluator import TEMPORAL_SCORE_MAP
        assert TEMPORAL_SCORE_MAP["CONSISTENT"] == 0.95
        assert TEMPORAL_SCORE_MAP["MINOR_DEVIATION"] == 0.75
        assert TEMPORAL_SCORE_MAP["INCONSISTENT"] == 0.40
        assert TEMPORAL_SCORE_MAP["IMPOSSIBLE"] == 0.10

    def test_spatial_score_map_values(self):
        from app.services.evaluator import SPATIAL_SCORE_MAP
        assert SPATIAL_SCORE_MAP["ACCURATE"] == 0.95
        assert SPATIAL_SCORE_MAP["MOSTLY_ACCURATE"] == 0.75
        assert SPATIAL_SCORE_MAP["INACCURATE"] == 0.35
        assert SPATIAL_SCORE_MAP["FABRICATED"] == 0.10

    def test_temporal_scores_are_deterministic(self):
        """Same category should ALWAYS produce the same score."""
        from app.services.evaluator import TEMPORAL_SCORE_MAP
        for _ in range(100):
            assert TEMPORAL_SCORE_MAP["CONSISTENT"] == 0.95

    def test_all_temporal_categories_produce_valid_scores(self):
        from app.services.evaluator import TEMPORAL_SCORE_MAP
        for category, score in TEMPORAL_SCORE_MAP.items():
            assert 0.0 <= score <= 1.0, f"{category} has invalid score {score}"

    def test_all_spatial_categories_produce_valid_scores(self):
        from app.services.evaluator import SPATIAL_SCORE_MAP
        for category, score in SPATIAL_SCORE_MAP.items():
            assert 0.0 <= score <= 1.0, f"{category} has invalid score {score}"


# ─────────────────────────────────────────────────
#  Test: Memory System
# ─────────────────────────────────────────────────

class TestMemorySystem:
    """Tests the sliding window memory and context retrieval."""

    def test_first_frame_returns_no_context(self):
        """First frame should get 'no context' message."""
        from app.services.memory import TemporalMemory
        mem = TemporalMemory.__new__(TemporalMemory)
        mem.frame_history_keys = []
        mem.chroma_collection = MagicMock()
        mem.chroma_collection.count.return_value = 0
        mem.embed_model = MagicMock()
        
        ctx = mem.get_recent_context()
        assert "No previous context" in ctx

    def test_context_includes_chronological_frames(self):
        """Context should include frames in insertion order."""
        from app.services.memory import TemporalMemory
        mem = TemporalMemory.__new__(TemporalMemory)
        mem.frame_history_keys = ["f1", "f2", "f3"]
        mem.chroma_collection = MagicMock()
        mem.chroma_collection.get.return_value = {
            "ids": ["f1", "f2", "f3"],
            "documents": ["car on road", "car at light", "car parked"]
        }
        mem.chroma_collection.count.return_value = 3
        mem.embed_model = MagicMock()
        
        ctx = mem.get_recent_context()
        assert "f1" in ctx
        assert "f2" in ctx
        assert "f3" in ctx
        # Check chronological order
        assert ctx.index("f1") < ctx.index("f2") < ctx.index("f3")


# ─────────────────────────────────────────────────
#  Test: Schema Validation
# ─────────────────────────────────────────────────

class TestSchemas:
    """Tests that Pydantic schemas validate correctly."""

    def test_evaluation_response_accepts_valid_data(self):
        from app.schemas import EvaluationResponse
        resp = EvaluationResponse(
            frame_id="frame_1",
            status="safe",
            sfs_score=0.95,
            tcs_score=0.75,
            combined_score=0.83,
            spatial_reasoning="Matches",
            temporal_reasoning="Consistent"
        )
        assert resp.status == "safe"
        assert resp.combined_score == 0.83

    def test_evaluation_response_rejects_invalid_status(self):
        from app.schemas import EvaluationResponse
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            EvaluationResponse(
                frame_id="frame_1",
                status="maybe",  # Invalid — must be "safe" or "hallucinated"
                sfs_score=0.5,
                tcs_score=0.5,
                combined_score=0.5,
                spatial_reasoning="test",
                temporal_reasoning="test"
            )

    def test_evaluation_request_requires_all_fields(self):
        from app.schemas import EvaluationRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            EvaluationRequest()  # Missing required fields
