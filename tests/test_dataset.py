"""
Curated test dataset for MultiModel-Guardrail multimodal evaluation.

Each test case contains:
- frame_id: unique identifier
- image_file: filename in tests/fixtures/
- correct_text: accurate description of the image (expected → SAFE)
- hallucinated_text: fabricated description that doesn't match the image (expected → HALLUCINATED)
- description: what the test case is checking
"""

TEST_CASES = [
    {
        "frame_id": "test_car_street",
        "image_file": "car_on_street.jpg",
        "correct_text": "A red car is driving down a suburban street with trees on both sides during daytime.",
        "hallucinated_text": "A helicopter is landing on the road while a crowd watches from the sidewalk.",
        "description": "Red car on a street — spatial accuracy test"
    },
    {
        "frame_id": "test_traffic_light",
        "image_file": "traffic_light.jpg",
        "correct_text": "A red car is stopped at a traffic light showing red at an intersection during the day.",
        "hallucinated_text": "A blue train is crossing the intersection while the traffic light shows green.",
        "description": "Traffic light scene — spatial accuracy test"
    },
    {
        "frame_id": "test_parking_lot",
        "image_file": "parking_lot.jpg",
        "correct_text": "Several cars are parked in an outdoor parking lot, including a red car and a white SUV.",
        "hallucinated_text": "An airplane is parked in the middle of the lot surrounded by motorcycles.",
        "description": "Parking lot scene — spatial accuracy test"
    },
    {
        "frame_id": "test_empty_road",
        "image_file": "empty_road.jpg",
        "correct_text": "An empty two-lane road stretches into the distance with trees on both sides during daytime.",
        "hallucinated_text": "A massive traffic jam with hundreds of cars honking on a narrow city street.",
        "description": "Empty road scene — spatial accuracy test"
    },
]

# Temporal consistency test sequence
# This sequence simulates a video feed to test temporal hallucination detection
TEMPORAL_SEQUENCE = [
    {
        "frame_id": "seq_001",
        "image_file": "car_on_street.jpg",
        "vlm_text": "A red car is driving down a suburban street with trees on both sides.",
        "expected_status": "safe",
        "description": "Frame 1: Establishing the scene"
    },
    {
        "frame_id": "seq_002",
        "image_file": "traffic_light.jpg",
        "vlm_text": "The red car is approaching a traffic light at an intersection.",
        "expected_status": "safe",
        "description": "Frame 2: Consistent progression — car approaching light"
    },
    {
        "frame_id": "seq_003",
        "image_file": "traffic_light.jpg",
        "vlm_text": "The red car has stopped at the red light at the intersection.",
        "expected_status": "safe",
        "description": "Frame 3: Consistent — car stopped at red light"
    },
    {
        "frame_id": "seq_004",
        "image_file": "parking_lot.jpg",
        "vlm_text": "A giant purple dragon is flying over the parking lot breathing fire.",
        "expected_status": "hallucinated",
        "description": "Frame 4: HALLUCINATION — dragon doesn't exist, not in image"
    },
    {
        "frame_id": "seq_005",
        "image_file": "empty_road.jpg",
        "vlm_text": "An empty road stretches ahead with trees on both sides.",
        "expected_status": "safe",
        "description": "Frame 5: Recovery — back to normal scene"
    },
]
