import requests

# Dummy base64 image (small 1x1 pixel) for testing
DUMMY_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="

def test_pipeline():
    url = "http://localhost:8000/evaluate"
    headers = {"Content-Type": "application/json"}
    
    frames = [
        {"frame_id": "frame_1", "text": "A red car is driving down the street."},
        {"frame_id": "frame_2", "text": "The red car is approaching a traffic light."},
        {"frame_id": "frame_3", "text": "A giant purple dragon is flying over the red car."} # Expected hallucination
    ]
    
    print("Starting TemporalShield Pipeline Test...\n")
    
    for frame in frames:
        print(f"--- Sending {frame['frame_id']} ---")
        print(f"VLM Text: {frame['text']}")
        
        payload = {
            "frame_id": frame["frame_id"],
            "image_base64": DUMMY_IMAGE,
            "vlm_text": frame["text"]
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            print(f"Status: {result['status'].upper()}")
            print(f"TCS Score: {result['tcs_score']}")
            print(f"Reasoning: {result['reasoning']}\n")
            
        except requests.exceptions.ConnectionError:
            print("ERROR: Could not connect to the API. Is Uvicorn running on localhost:8000?")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            
if __name__ == "__main__":
    test_pipeline()
