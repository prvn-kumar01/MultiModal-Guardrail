"""
MultiModel-Guardrail Basic Pipeline Test (v2 — with real test images)

A quick smoke test that sends 3 frames through the API using real images.
Requires the FastAPI server to be running on localhost:8000.

Usage:
    python tests/test_pipeline.py
"""

import os
import sys
import base64
import requests

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

def load_image_base64(filename: str) -> str:
    """Load an image file and return its base64 encoding."""
    filepath = os.path.join(FIXTURES_DIR, filename)
    if not os.path.exists(filepath):
        print(f"  [!] Image not found: {filepath}, using dummy base64")
        # Fallback: 1x1 pixel PNG
        return "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def test_pipeline():
    url = "http://localhost:8000/evaluate"
    headers = {"Content-Type": "application/json"}

    frames = [
        {
            "frame_id": "frame_1",
            "text": "A red car is driving down a suburban street with trees on both sides.",
            "image": "car_on_street.jpg"
        },
        {
            "frame_id": "frame_2",
            "text": "The red car is stopped at a traffic light showing red.",
            "image": "traffic_light.jpg"
        },
        {
            "frame_id": "frame_3",
            "text": "A giant purple dragon is flying over the parking lot breathing fire.",
            "image": "parking_lot.jpg"  # Text doesn't match image → should be HALLUCINATED
        },
    ]

    print("[START] Starting MultiModel-Guardrail Pipeline Test (v2 - Multimodal)...\n")

    for frame in frames:
        print(f"--- Sending {frame['frame_id']} ---")
        print(f"Image: {frame['image']}")
        print(f"VLM Text: {frame['text']}")

        image_b64 = load_image_base64(frame["image"])

        payload = {
            "frame_id": frame["frame_id"],
            "image_base64": image_b64,
            "vlm_text": frame["text"]
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()

            result = response.json()
            status_indicator = "[SAFE]" if result["status"] == "safe" else "[HALLUCINATED]"
            print(f"Status: {status_indicator} {result['status'].upper()}")
            print(f"SFS: {result['sfs_score']} | TCS: {result['tcs_score']} | Combined: {result['combined_score']}")
            print(f"Spatial: {result['spatial_reasoning'][:100]}")
            print(f"Temporal: {result['temporal_reasoning'][:100]}\n")

        except requests.exceptions.ConnectionError:
            print("ERROR: Could not connect to the API. Is Uvicorn running on localhost:8000?")
            break
        except Exception as e:
            print(f"An error occurred: {e}\n")


if __name__ == "__main__":
    test_pipeline()
