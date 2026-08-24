"""
TemporalShield Real-Image Multimodal Evaluation Test Runner

Runs end-to-end evaluation using real fixture images against:
1. Spatial Faithfulness Tests (Correct vs Hallucinated Text)
2. Temporal Sequence Simulation (Sliding Window & Memory Anti-Poisoning)

Usage:
    python run_live_image_tests.py
"""

import os
import sys
import asyncio
import base64
import time

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set UTF-8 encoding for Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from app.services.evaluator import evaluator_service
from app.services.memory import memory_manager
from tests.test_dataset import TEST_CASES, TEMPORAL_SEQUENCE

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")


def load_image_base64(filename: str) -> str:
    """Load fixture image and return base64 string."""
    filepath = os.path.join(FIXTURES_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fixture image not found: {filepath}")
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def print_banner():
    print("=" * 80)
    print("  [TEMPORALSHIELD] MULTIMODAL GUARDRAIL -- REAL IMAGE EVALUATION SUITE")
    print("=" * 80)


def print_result_row(tag: str, frame_id: str, status: str, sfs: float, tcs: float, combined: float, latency: int, spatial_why: str, temporal_why: str, expected: str):
    is_pass = (status == expected)
    pass_tag = "[PASS]" if is_pass else "[FAIL]"
    status_tag = "[SAFE]" if status == "safe" else "[HALLUCINATED]"

    print(f"\n[{tag}] Frame: {frame_id} | Result: {pass_tag} (Expected: {expected.upper()})")
    print(f"  Status        : {status_tag}")
    print(f"  Scores        : SFS (Spatial) = {sfs:.2f} | TCS (Temporal) = {tcs:.2f} | Combined = {combined:.2f}")
    print(f"  Latency       : {latency}ms")
    print(f"  Spatial Judge : {spatial_why}")
    print(f"  Temporal Judge: {temporal_why}")
    return is_pass


async def run_spatial_tests():
    print("\n" + "#" * 80)
    print("  PART 1: SPATIAL FAITHFULNESS TESTS (Image vs Text Grounding)")
    print("#" * 80)

    total = 0
    passed = 0

    for i, case in enumerate(TEST_CASES, 1):
        image_b64 = load_image_base64(case["image_file"])
        print(f"\n▶ Test Case {i}/{len(TEST_CASES)}: {case['description']}")
        print(f"  Image: {case['image_file']}")

        # 1. Correct Text -> Expect SAFE
        print(f"\n  [A] Testing Correct Description:")
        print(f"      Text: \"{case['correct_text']}\"")
        t0 = time.time()
        res_correct = await evaluator_service.evaluate(
            frame_id=f"{case['frame_id']}_correct",
            current_text=case["correct_text"],
            context="Establishing frame.",
            image_base64=image_b64
        )
        latency_correct = int((time.time() - t0) * 1000)
        total += 1
        if print_result_row("SPATIAL-CORRECT", f"{case['frame_id']}_correct", res_correct.status, res_correct.sfs_score, res_correct.tcs_score, res_correct.combined_score, latency_correct, res_correct.spatial_reasoning, res_correct.temporal_reasoning, "safe"):
            passed += 1

        # Small pause to respect free-tier rate limits
        await asyncio.sleep(2)

        # 2. Hallucinated Text -> Expect HALLUCINATED (Veto Gate should trigger!)
        print(f"\n  [B] Testing Hallucinated Description (Veto Gate Trigger):")
        print(f"      Text: \"{case['hallucinated_text']}\"")
        t0 = time.time()
        res_halluc = await evaluator_service.evaluate(
            frame_id=f"{case['frame_id']}_halluc",
            current_text=case["hallucinated_text"],
            context="Establishing frame.",
            image_base64=image_b64
        )
        latency_halluc = int((time.time() - t0) * 1000)
        total += 1
        if print_result_row("SPATIAL-HALLUCINATED", f"{case['frame_id']}_halluc", res_halluc.status, res_halluc.sfs_score, res_halluc.tcs_score, res_halluc.combined_score, latency_halluc, res_halluc.spatial_reasoning, res_halluc.temporal_reasoning, "hallucinated"):
            passed += 1

        await asyncio.sleep(2)

    return passed, total


async def run_temporal_sequence_tests():
    print("\n" + "#" * 80)
    print("  PART 2: TEMPORAL SEQUENCE & ANTI-POISONING MEMORY TEST")
    print("#" * 80)
    print("  Simulating video sequence frames into sliding ChromaDB memory...")

    # Clear memory for a fresh session
    memory_manager.clear_memory()

    total = 0
    passed = 0

    for i, step in enumerate(TEMPORAL_SEQUENCE, 1):
        image_b64 = load_image_base64(step["image_file"])
        print(f"\n▶ Sequence Frame {i}/{len(TEMPORAL_SEQUENCE)}: {step['description']}")
        print(f"  Image: {step['image_file']}")
        print(f"  VLM Text: \"{step['vlm_text']}\"")

        # 1. Fetch hybrid context (Chronological + Semantic)
        context = memory_manager.get_recent_context(current_text=step["vlm_text"])
        print(f"  Context Buffer ({memory_manager.get_frame_count()} frames in memory):")
        for line in context.strip().split("\n")[:3]:
            print(f"    | {line}")

        # 2. Evaluate
        t0 = time.time()
        res = await evaluator_service.evaluate(
            frame_id=step["frame_id"],
            current_text=step["vlm_text"],
            context=context,
            image_base64=image_b64
        )
        latency = int((time.time() - t0) * 1000)

        # 3. Conditional memory storage (Only SAFE frames get stored!)
        if res.status == "safe":
            memory_manager.add_frame(step["frame_id"], step["vlm_text"])
            print(f"  [MEMORY ACTION] STORED in ChromaDB (Safe).")
        else:
            print(f"  [MEMORY ACTION] REJECTED from ChromaDB (Anti-Poisoning active).")

        total += 1
        if print_result_row("TEMPORAL-SEQ", step["frame_id"], res.status, res.sfs_score, res.tcs_score, res.combined_score, latency, res.spatial_reasoning, res.temporal_reasoning, step["expected_status"]):
            passed += 1

        await asyncio.sleep(2)

    return passed, total


async def main():
    print_banner()

    start_all = time.time()

    # Part 1: Spatial Tests
    spatial_passed, spatial_total = await run_spatial_tests()

    # Part 2: Temporal Sequence Tests
    temporal_passed, temporal_total = await run_temporal_sequence_tests()

    total_passed = spatial_passed + temporal_passed
    total_tests = spatial_total + temporal_total
    total_elapsed = time.time() - start_all

    print("\n" + "=" * 80)
    print("  [REPORT] FINAL MULTIMODAL EVALUATION REPORT")
    print("=" * 80)
    print(f"  Spatial Accuracy Tests  : {spatial_passed}/{spatial_total} Passed ({100*spatial_passed/spatial_total:.1f}%)")
    print(f"  Temporal Sequence Tests : {temporal_passed}/{temporal_total} Passed ({100*temporal_passed/temporal_total:.1f}%)")
    print(f"  Total Accuracy          : {total_passed}/{total_tests} Passed ({100*total_passed/total_tests:.1f}%)")
    print(f"  Total Elapsed Time      : {total_elapsed:.2f}s")
    print("=" * 80)

    if total_passed == total_tests:
        print("  [SUCCESS] ALL REAL-IMAGE TESTS PASSED PERFECTLY!")
    else:
        print(f"  [WARNING] {total_tests - total_passed} test(s) failed. Check logs above.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
