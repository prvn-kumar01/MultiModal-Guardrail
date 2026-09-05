"""
MultiModel-Guardrail Real-Time Video Evaluation CLI

Usage:
    python run_video_eval.py --video sample.mp4 --interval 1.0 --max-frames 10
    python run_video_eval.py --webcam 0 --interval 2.0
"""

import os
import sys
import argparse
import asyncio
import time

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.video_evaluator import video_evaluator_service
from app.services.memory import memory_manager
from app.utils.logger import get_logger

logger = get_logger("multimodel_guardrail.cli")

def print_banner():
    print("=" * 80)
    print("  🛡️  MULTIMODEL-GUARDRAIL REAL-TIME VIDEO GUARDRAIL EVALUATOR")
    print("=" * 80)

def frame_callback(result):
    status_tag = "[SAFE ✅]" if result["status"] == "safe" else "[HALLUCINATED 🚨]"
    cut_tag = " [SCENE CUT DETECTED]" if result.get("is_scene_cut") else ""
    
    print(f"\n--- {result['frame_id']}{cut_tag} ---")
    print(f"VLM Caption : {result['vlm_text']}")
    print(f"Status      : {status_tag}")
    print(f"Scores      : SFS (Spatial)={result['sfs_score']:.2f} | TCS (Temporal)={result['tcs_score']:.2f} | Combined={result['combined_score']:.2f}")
    print(f"Spatial Why : {result['spatial_reasoning']}")
    print(f"Temporal Why: {result['temporal_reasoning']}")
    print(f"Active Context Buffer: {result['memory_context_size']} frames")

async def main():
    parser = argparse.ArgumentParser(description="Real-Time Video Multimodal Guardrail Evaluator")
    parser.add_argument("--video", type=str, default=None, help="Path to video file (e.g. video.mp4)")
    parser.add_argument("--webcam", type=int, default=None, help="Webcam device index (e.g. 0)")
    parser.add_argument("--interval", type=float, default=1.0, help="Sample interval in seconds (default: 1.0s)")
    parser.add_argument("--max-frames", type=int, default=10, help="Maximum frames to evaluate (default: 10)")
    args = parser.parse_args()

    print_banner()

    video_source = args.video
    if args.webcam is not None:
        video_source = args.webcam

    if not video_source:
        print("[!] No video file or webcam specified.")
        print("    Example usage: python run_video_eval.py --video sample.mp4 --interval 1.0")
        print("    Running quick pipeline verification test instead...\n")
        from tests.test_pipeline import test_pipeline
        test_pipeline()
        return

    print(f"Source       : {video_source}")
    print(f"Sampling Rate: 1 frame every {args.interval}s")
    print(f"Max Frames   : {args.max_frames}")
    print("-" * 80)

    start_time = time.time()
    try:
        results = await video_evaluator_service.evaluate_video_file(
            video_path=video_source,
            sample_interval_sec=args.interval,
            max_frames=args.max_frames,
            on_frame_processed=frame_callback
        )
        total_time = time.time() - start_time
        safe_count = sum(1 for r in results if r["status"] == "safe")
        halluc_count = sum(1 for r in results if r["status"] == "hallucinated")
        avg_sfs = sum(r["sfs_score"] for r in results) / len(results) if results else 0
        avg_tcs = sum(r["tcs_score"] for r in results) / len(results) if results else 0

        print("\n" + "=" * 80)
        print("  EVALUATION SUMMARY")
        print("=" * 80)
        print(f"Total Frames Processed : {len(results)}")
        print(f"Safe Frames            : {safe_count} ✅")
        print(f"Hallucinated Frames    : {halluc_count} 🚨")
        print(f"Average Spatial (SFS)  : {avg_sfs:.2f}")
        print(f"Average Temporal (TCS) : {avg_tcs:.2f}")
        print(f"Total Elapsed Time     : {total_time:.2f}s")
        print("=" * 80)

    except Exception as e:
        print(f"\n[ERROR] Video Evaluation failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())
