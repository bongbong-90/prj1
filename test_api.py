import requests
import os
import json
import time

BASE_URL = "http://127.0.0.1:8001"

def wait_for_server():
    print("Waiting for server to start...")
    for _ in range(15):
        try:
            r = requests.get(BASE_URL + "/")
            if r.status_code == 200:
                print("Server is up!")
                return True
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(1)
    print("Server failed to start in time.")
    return False

def test_classify(image_path):
    print(f"\n[Test] /api/classify with {image_path}")
    url = f"{BASE_URL}/api/classify"
    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, files=files)
    print(f"Status: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))

def test_detect(image_path):
    print(f"\n[Test] /api/detect with {image_path}")
    url = f"{BASE_URL}/api/detect"
    with open(image_path, "rb") as f:
        files = {"file": f}
        data = {"confidence_threshold": 0.5}
        response = requests.post(url, files=files, data=data)
    print(f"Status: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:300] + "\n... (truncated)")

def test_face_compare(image_path1, image_path2):
    print(f"\n[Test] /api/face-compare")
    url = f"{BASE_URL}/api/face-compare"
    with open(image_path1, "rb") as f1, open(image_path2, "rb") as f2:
        files = {
            "file1": ("img1.jpg", f1, "image/jpeg"),
            "file2": ("img2.jpg", f2, "image/jpeg")
        }
        data = {"threshold": 0.7}
        response = requests.post(url, files=files, data=data)
    print(f"Status: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))

def test_ocr(image_path):
    print(f"\n[Test] /api/ocr with {image_path}")
    url = f"{BASE_URL}/api/ocr"
    with open(image_path, "rb") as f:
        files = {"file": f}
        response = requests.post(url, files=files)
    print(f"Status: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))

def test_pose(image_path):
    print(f"\n[Test] /api/pose with {image_path}")
    url = f"{BASE_URL}/api/pose"
    with open(image_path, "rb") as f:
        files = {"file": f}
        data = {"confidence_threshold": 0.7, "keypoint_threshold": 0.5}
        response = requests.post(url, files=files, data=data)
    print(f"Status: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False)[:300] + "\n... (truncated)")

if __name__ == "__main__":
    if wait_for_server():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Test paths based on the ones downloaded by previous scripts
        sample_img = os.path.join(script_dir, "sample_image.jpg")
        sample_det = os.path.join(script_dir, "sample_detection.jpg")
        sample_kor = os.path.join(script_dir, "sample_korean.png")
        sample_pose = os.path.join(script_dir, "sample_pose.jpg")
        
        # Using sample_image.jpg as a fallback if specific ones don't exist
        
        print("====== API TESTS ======")
        
        if os.path.exists(sample_img):
            test_classify(sample_img)
        
        if os.path.exists(sample_det):
            test_detect(sample_det)
        elif os.path.exists(sample_img):
            test_detect(sample_img)
            
        test_face_compare_image = sample_img
        if os.path.exists(test_face_compare_image):
            test_face_compare(test_face_compare_image, test_face_compare_image)
            
        if os.path.exists(sample_kor):
            test_ocr(sample_kor)
        elif os.path.exists(sample_img):
            test_ocr(sample_img)
            
        if os.path.exists(sample_pose):
            test_pose(sample_pose)
        elif os.path.exists(sample_img):
            test_pose(sample_img)
            
        print("====== FINISHED ======")
