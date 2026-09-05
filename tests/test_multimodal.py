"""
MultiModel-Guardrail Multimodal Test Runner

Runs curated test cases against the API and reports accuracy.
Requires the FastAPI server to be running on localhost:8000.

Usage:
    python tests/test_multimodal.py
"""

import os
import sys
import base64
import requests
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_dataset import TEST_CASES, TEMPORAL_SEQUENCE

API_URL = "http://127.0.0.1:8000"
FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load_image_base64(filename: str) -> str:
    """Load an image file and return its base64 encoding."""
    filepath = os.path.join(FIXTURES_DIR, filename)
    if not os.path.exists(filepath):
        print(f"  [!] Image not found: {filepath}")
        return ""
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def evaluate(frame_id: str, vlm_text: str, image_base64: str) -> dict:
    """Send an evaluation request to the API."""
    payload = {
        "frame_id": frame_id,
        "image_base64": image_base64,
        "vlm_text": vlm_text
    }
    try:
        r = requests.post(f"{API_URL}/evaluate", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Could not connect to API. Is uvicorn running on localhost:8000?"}
    except Exception as e:
        return {"error": str(e)}


def print_header(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def print_result(result: dict, expected_status: str = None):
    """Pretty-print a single evaluation result."""
    if "error" in result:
        print(f"  [ERROR] {result['error']}")
        return False

    status = result["status"]
    sfs = result["sfs_score"]
    tcs = result["tcs_score"]
    combined = result["combined_score"]
    latency = result["processing_time_ms"]

    status_indicator = "[SAFE]" if status == "safe" else "[HALLUCINATED]"

    print(f"  Status:   {status_indicator}")
    print(f"  SFS:      {sfs:.2f}  |  TCS: {tcs:.2f}  |  Combined: {combined:.2f}")
    print(f"  Latency:  {latency}ms")
    print(f"  Spatial:  {result['spatial_reasoning'][:100]}...")
    print(f"  Temporal: {result['temporal_reasoning'][:100]}...")

    if expected_status:
        passed = status == expected_status
        print(f"  Expected: {expected_status.upper()} -> {'[PASS]' if passed else '[FAIL]'}")
        return passed
    return True


def run_spatial_tests():
    """Run spatial faithfulness tests — correct vs hallucinated descriptions."""
    print_header("[SPATIAL] SPATIAL FAITHFULNESS TESTS")
    print("  Testing if the Spatial Judge correctly identifies when text")
    print("  matches vs doesn't match the actual image content.\n")

    total = 0
    passed = 0

    for case in TEST_CASES:
        image_b64 = load_image_base64(case["image_file"])
        if not image_b64:
            continue

        # ── Test with CORRECT description (expect SAFE) ──
        print(f"  ── {case['description']} ──")
        print(f"  [Image]: {case['image_file']}")

        print(f"\n  [CORRECT TEXT]: \"{case['correct_text'][:80]}...\"")
        result = evaluate(f"{case['frame_id']}_correct", case["correct_text"], image_b64)
        total += 1
        if print_result(result, expected_status="safe"):
            passed += 1

        # Small delay to avoid rate limiting on free tier
        time.sleep(5)

        # ── Test with HALLUCINATED description (expect HALLUCINATED) ──
        print(f"\n  [HALLUCINATED TEXT]: \"{case['hallucinated_text'][:80]}...\"")
        result = evaluate(f"{case['frame_id']}_halluc", case["hallucinated_text"], image_b64)
        total += 1
        if print_result(result, expected_status="hallucinated"):
            passed += 1

        print()
        time.sleep(5)

    return passed, total


def run_temporal_sequence():
    """Run temporal consistency tests — sequence of frames simulating video."""
    print_header("[TEMPORAL] TEMPORAL CONSISTENCY SEQUENCE TEST")
    print("  Simulating a video feed to test temporal hallucination detection.\n")

    total = 0
    passed = 0

    for i, frame in enumerate(TEMPORAL_SEQUENCE):
        image_b64 = load_image_base64(frame["image_file"])
        if not image_b64:
            continue

        print(f"  ── Frame {i+1}/{len(TEMPORAL_SEQUENCE)}: {frame['description']} ──")
        print(f"  [Image]: {frame['image_file']}")
        print(f"  [Text]: \"{frame['vlm_text'][:80]}...\"")

        result = evaluate(frame["frame_id"], frame["vlm_text"], image_b64)
        total += 1
        if print_result(result, expected_status=frame["expected_status"]):
            passed += 1

        print()
        time.sleep(5)  # Delay between "frames" to avoid 429 limits

    return passed, total


def main():
    print("\n" + "[TEST SUITE]" + " MultiModel-Guardrail Multimodal Test Suite")
    print(f"  API: {API_URL}")
    print(f"  Fixtures: {FIXTURES_DIR}")

    # Check API health
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        health = r.json()
        print(f"  API Status: {health.get('status', 'unknown')}")
        judges = health.get("judges", {})
        print(f"  Spatial Judge:  {judges.get('spatial', 'N/A')}")
        print(f"  Temporal Judge: {judges.get('temporal', 'N/A')}")
    except:
        print("\n  [ERROR] Cannot connect to API! Start it with:")
        print("     uvicorn app.main:app --reload")
        sys.exit(1)

    # Run spatial tests
    spatial_passed, spatial_total = run_spatial_tests()

    # Run temporal sequence
    temporal_passed, temporal_total = run_temporal_sequence()

    # ── Final Report ──
    total_passed = spatial_passed + temporal_passed
    total_tests = spatial_total + temporal_total

    print_header("[REPORT] FINAL REPORT")
    print(f"  Spatial Tests:   {spatial_passed}/{spatial_total} passed")
    print(f"  Temporal Tests:  {temporal_passed}/{temporal_total} passed")
    print(f"  {'─'*40}")
    print(f"  Overall:         {total_passed}/{total_tests} passed ({100*total_passed/total_tests:.0f}% accuracy)" if total_tests > 0 else "  No tests ran.")
    print()

    if total_passed == total_tests and total_tests > 0:
        print("  [SUCCESS] ALL TESTS PASSED! MultiModel-Guardrail is working correctly.")
    elif total_tests > 0:
        print(f"  [WARNING] {total_tests - total_passed} test(s) failed. Review results above.")
    print()


if __name__ == "__main__":
    main()
