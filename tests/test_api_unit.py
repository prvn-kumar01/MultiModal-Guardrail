"""
Zero-dependency unit & FastAPI endpoint test suite using stdlib unittest + TestClient.
Does not require pytest or external API keys.

Usage:
    python -m unittest tests/test_api_unit.py -v
"""

import unittest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.schemas import EvaluationRequest, EvaluationResponse, GuardrailPolicyUpdate
from app.services.evaluator import (
    EvaluatorService,
    SPATIAL_SCORE_MAP,
    TEMPORAL_SCORE_MAP,
    _extract_json,
)


class TestEvaluatorCore(unittest.IsolatedAsyncioTestCase):
    async def test_veto_gate_rejects_low_spatial_despite_high_temporal(self):
        service = EvaluatorService()
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(
            return_value={
                "sfs_score": SPATIAL_SCORE_MAP["FABRICATED"],  # 0.10
                "reasoning": "[FABRICATED] Not in image.",
            }
        )
        service._evaluate_temporal = AsyncMock(
            return_value={
                "tcs_score": TEMPORAL_SCORE_MAP["CONSISTENT"],  # 0.95
                "reasoning": "[CONSISTENT] Consistent with history.",
            }
        )

        res = await service.evaluate("f1", "A purple dragon", "context", "ZmFrZQ==")
        self.assertEqual(res.status, "hallucinated")
        self.assertTrue(res.veto_triggered)
        self.assertEqual(res.combined_score, 0.10)

    async def test_weighted_formula_safe_and_hallucinated(self):
        service = EvaluatorService()
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(
            return_value={"sfs_score": 0.95, "reasoning": "[ACCURATE] OK"}
        )
        service._evaluate_temporal = AsyncMock(
            return_value={"tcs_score": 0.40, "reasoning": "[INCONSISTENT] Teleport"}
        )

        res = await service.evaluate("f2", "A car appeared", "ctx", "ZmFrZQ==")
        expected = round(0.4 * 0.95 + 0.6 * 0.40, 2)  # 0.62
        self.assertEqual(res.combined_score, expected)
        self.assertFalse(res.veto_triggered)
        self.assertEqual(res.status, "hallucinated")

    async def test_custom_policy_override_applies(self):
        service = EvaluatorService()
        service._has_gemini_key = True
        service._has_groq_key = True
        service._evaluate_spatial = AsyncMock(
            return_value={"sfs_score": 0.75, "reasoning": "[MOSTLY_ACCURATE] OK"}
        )
        service._evaluate_temporal = AsyncMock(
            return_value={"tcs_score": 0.75, "reasoning": "[MINOR_DEVIATION] OK"}
        )

        # Combined = 0.75: passes default 0.70, fails strict 0.85
        res_strict = await service.evaluate(
            "f3",
            "Red car",
            "ctx",
            "ZmFrZQ==",
            policy={
                "spatial_weight": 0.5,
                "temporal_weight": 0.5,
                "combined_threshold": 0.85,
                "veto_threshold": 0.5,
            },
        )
        self.assertEqual(res_strict.status, "hallucinated")
        self.assertEqual(res_strict.threshold_used, 0.85)

    def test_extract_json_handles_fences_and_prose(self):
        raw = 'Here is the analysis:\n```json\n{"rating": "ACCURATE", "reasoning": "Looks good"}\n```\nDone.'
        extracted = _extract_json(raw)
        self.assertIn('"rating": "ACCURATE"', extracted)

        plain_prose = 'Verdict: {"rating": "FABRICATED", "reasoning": "No dragon"}'
        self.assertEqual(
            _extract_json(plain_prose),
            '{"rating": "FABRICATED", "reasoning": "No dragon"}',
        )

    def test_gemini_fallback_on_503_unavailable(self):
        from types import SimpleNamespace
        import app.services.evaluator as eval_mod

        eval_mod._active_gemini_model = None
        calls = []

        def fake_generate_content(model, contents):
            calls.append(model)
            if model == "gemini-3.6-flash":
                raise RuntimeError("503 UNAVAILABLE. high demand")
            return SimpleNamespace(text='{"rating": "ACCURATE", "reasoning": "Fallback ok"}')

        mock_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        res = eval_mod.generate_gemini_with_fallback(mock_client, "gemini-3.6-flash", ["prompt"])
        self.assertEqual(calls, ["gemini-3.6-flash", "gemini-3.5-flash-lite"])
        self.assertIn("ACCURATE", res.text)
        eval_mod._active_gemini_model = None


class TestSchemasValidation(unittest.TestCase):
    def test_strips_data_uri_prefix_from_image_base64(self):
        req = EvaluationRequest(
            frame_id="frame_1",
            image_base64="data:image/jpeg;base64,/9j/4AAQ",
            vlm_text="Red car",
        )
        self.assertEqual(req.image_base64, "/9j/4AAQ")

    def test_rejects_blank_vlm_text(self):
        with self.assertRaises(Exception):
            EvaluationRequest(
                frame_id="frame_1",
                image_base64="ZmFrZQ==",
                vlm_text="   ",
            )


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.main import app

        cls.client = TestClient(app)

    def test_health_and_policy_and_fixtures_endpoints(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        body = h.json()
        self.assertEqual(body["status"], "healthy")
        self.assertIn("max_window_size", body)
        self.assertIn("policy", body)
        self.assertIn("stats", body)

        p = self.client.get("/api/policy")
        self.assertEqual(p.status_code, 200)
        self.assertIn("balanced", p.json()["presets"])

        # Invalid policy weight sum must fail with 400
        bad_pol = self.client.put(
            "/api/policy",
            json={
                "spatial_weight": 0.9,
                "temporal_weight": 0.9,
                "combined_threshold": 0.7,
                "veto_threshold": 0.5,
            },
        )
        self.assertEqual(bad_pol.status_code, 400)

        # Fixtures and temporal benchmark load cleanly
        fx = self.client.get("/api/fixtures")
        self.assertEqual(fx.status_code, 200)
        self.assertGreaterEqual(len(fx.json()), 1)

        tb = self.client.get("/api/temporal-benchmark")
        self.assertEqual(tb.status_code, 200)
        self.assertEqual(len(tb.json()), 5)

        # Missing /api route should return 404 JSON rather than SPA index.html
        missing = self.client.get("/api/does-not-exist")
        self.assertEqual(missing.status_code, 404)

    def test_evaluate_endpoint_and_memory_and_audit_flow(self):
        self.client.post("/reset-memory")
        self.client.delete("/api/history")

        mock_resp = EvaluationResponse(
            frame_id="unit_frame_1",
            status="safe",
            sfs_score=0.95,
            tcs_score=0.95,
            combined_score=0.95,
            spatial_reasoning="[ACCURATE] Verified.",
            temporal_reasoning="[CONSISTENT] Verified.",
            veto_triggered=False,
            confidence="high",
            threshold_used=0.70,
        )

        with patch("app.main.evaluator_service.evaluate", new=AsyncMock(return_value=mock_resp)):
            res = self.client.post(
                "/evaluate",
                json={
                    "frame_id": "unit_frame_1",
                    "image_base64": "ZmFrZQ==",
                    "vlm_text": "A red car on a sunny road.",
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["status"], "safe")

            # Safe frame should be stored in memory and recorded in audit history
            mem = self.client.get("/memory").json()
            self.assertEqual(mem["count"], 1)
            self.assertEqual(mem["frames"][0]["frame_id"], "unit_frame_1")

            hist = self.client.get("/api/history").json()
            self.assertEqual(len(hist["items"]), 1)
            self.assertEqual(hist["items"][0]["frame_id"], "unit_frame_1")

            stats = self.client.get("/api/stats").json()
            self.assertEqual(stats["total_evaluations"], 1)
            self.assertEqual(stats["safe_count"], 1)

        # Clean up test artifacts from local state
        self.client.post("/reset-memory")
        self.client.delete("/api/history")


if __name__ == "__main__":
    unittest.main()
