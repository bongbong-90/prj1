import os
import io
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
from PIL import Image
import urllib.request
import json
import numpy as np

# 얼굴 인식용 
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
except ImportError:
    pass

# OCR 용
try:
    import easyocr
except ImportError:
    pass

# COCO 80 Classes (for detection)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A',
    'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
    'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A', 'toilet', 'N/A',
    'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

KEYPOINT_NAMES_KR = [
    '코', '왼눈', '오른눈', '왼귀', '오른귀',
    '왼어깨', '오른어깨', '왼팔꿈치', '오른팔꿈치',
    '왼손목', '오른손목', '왼엉덩이', '오른엉덩이',
    '왼무릎', '오른무릎', '왼발목', '오른발목'
]

class ModelManager:
    def __init__(self):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.models = {
            'classification': None,
            'detection': None,
            'face_recognition': None,
            'ocr': None,
            'pose_estimation': None
        }
        self.imagenet_labels = None
        
    def _download_imagenet_labels(self):
        if self.imagenet_labels is not None:
            return self.imagenet_labels
            
        labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        labels_path = os.path.join(os.path.dirname(__file__), "imagenet_labels.json")

        if not os.path.exists(labels_path):
            urllib.request.urlretrieve(labels_url, labels_path)

        with open(labels_path, "r", encoding="utf-8") as f:
            self.imagenet_labels = json.load(f)

        return self.imagenet_labels

    def get_classification_model(self):
        if self.models['classification'] is None:
            print("[LazyLoad] Loading Classification Model (MobileNetV2)...")
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            model = model.to(self.device)
            model.eval()
            self.models['classification'] = model
            self._download_imagenet_labels()
        return self.models['classification']

    def get_detection_model(self):
        if self.models['detection'] is None:
            print("[LazyLoad] Loading Detection Model (Faster R-CNN)...")
            weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
            model = model.to(self.device)
            model.eval()
            self.models['detection'] = model
        return self.models['detection']

    def get_face_recognition_models(self):
        if self.models['face_recognition'] is None:
            print("[LazyLoad] Loading Face Recognition Models (MTCNN, InceptionResnetV1)...")
            mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=self.device)
            resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            self.models['face_recognition'] = (mtcnn, resnet)
        return self.models['face_recognition']

    def get_ocr_model(self):
        if self.models['ocr'] is None:
            print("[LazyLoad] Loading EasyOCR Model...")
            reader = easyocr.Reader(['ko', 'en'])
            self.models['ocr'] = reader
        return self.models['ocr']

    def get_pose_estimation_model(self):
        if self.models['pose_estimation'] is None:
            print("[LazyLoad] Loading Pose Estimation Model (KeypointRCNN)...")
            weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
            model = keypointrcnn_resnet50_fpn(weights=weights)
            model = model.to(self.device)
            model.eval()
            self.models['pose_estimation'] = model
        return self.models['pose_estimation']

manager = ModelManager()

# ================= Inference Functions =================

def run_classification(image_bytes: bytes):
    model = manager.get_classification_model()
    labels = manager._download_imagenet_labels()
    
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to(manager.device)

    with torch.no_grad():
        output = model(img_tensor)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_idx = torch.topk(probabilities, 5)

    results = []
    for prob, idx in zip(top5_prob, top5_idx):
        results.append({
            "class": labels[idx.item()],
            "probability": round(prob.item() * 100, 2)
        })
        
    return results

def run_detection(image_bytes: bytes, confidence_threshold: float = 0.5):
    model = manager.get_detection_model()
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(manager.device)

    with torch.no_grad():
        predictions = model(img_tensor)
        
    prediction = predictions[0]
    boxes = prediction['boxes'].cpu()
    labels = prediction['labels'].cpu()
    scores = prediction['scores'].cpu()

    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]
    
    results = []
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.int().tolist()
        class_name = COCO_CLASSES[label.item()]
        results.append({
            "class": class_name,
            "confidence": round(score.item() * 100, 2),
            "box": [x1, y1, x2, y2]
        })
        
    return results

def run_face_compare(image1_bytes: bytes, image2_bytes: bytes, threshold: float = 0.7):
    mtcnn, resnet = manager.get_face_recognition_models()
    
    img1 = Image.open(io.BytesIO(image1_bytes)).convert('RGB')
    img2 = Image.open(io.BytesIO(image2_bytes)).convert('RGB')
    
    face1 = mtcnn(img1)
    face2 = mtcnn(img2)
    
    if face1 is None or face2 is None:
        return {"error": "Could not detect face in one or both images."}

    face1_tensor = face1.unsqueeze(0).to(manager.device)
    face2_tensor = face2.unsqueeze(0).to(manager.device)

    with torch.no_grad():
        emb1 = resnet(face1_tensor)
        emb2 = resnet(face2_tensor)

    cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
    similarity = cos(emb1, emb2).item()
    
    return {
        "similarity": round(similarity, 4),
        "threshold": threshold,
        "is_same_person": similarity >= threshold
    }

def run_ocr(image_bytes: bytes):
    reader = manager.get_ocr_model()
    
    results = reader.readtext(image_bytes)
    
    parsed_results = []
    for (bbox, text, prob) in results:
        # EasyOCR bbox returns: [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        # Convert values to int
        box = [[int(pt[0]), int(pt[1])] for pt in bbox]
        parsed_results.append({
            "text": text,
            "confidence": round(prob, 4),
            "box": box
        })
        
    return parsed_results

def run_pose_estimation(image_bytes: bytes, confidence_threshold: float = 0.7, kp_threshold: float = 0.5):
    model = manager.get_pose_estimation_model()
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(manager.device)

    with torch.no_grad():
        predictions = model(img_tensor)

    prediction = predictions[0]
    boxes = prediction['boxes'].cpu()
    scores = prediction['scores'].cpu()
    keypoints = prediction['keypoints'].cpu()           # [N, 17, 3] (x, y, score)
    keypoints_scores = prediction['keypoints_scores'].cpu()  # [N, 17]

    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    keypoints = keypoints[mask]
    keypoints_scores = keypoints_scores[mask]
    
    results = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i].int().tolist()
        kps = keypoints[i]
        kps_scores = keypoints_scores[i]
        
        person_keypoints = []
        for j in range(17):
            x, y, v = kps[j].tolist()
            kp_score = kps_scores[j].item()
            if kp_score >= kp_threshold:
                person_keypoints.append({
                    "part": KEYPOINT_NAMES_KR[j],
                    "x": int(x),
                    "y": int(y),
                    "confidence": round(kp_score, 4)
                })
                
        results.append({
            "person_index": i + 1,
            "box_confidence": round(scores[i].item() * 100, 2),
            "box": [x1, y1, x2, y2],
            "keypoints": person_keypoints
        })

    return results

def run_streamer_assist(image_bytes: bytes):
    """
    1인 미디어 편집 도우미용 통합 분석 로직 (MVP)
    """
    # 1. 객체 탐지
    detect_results = run_detection(image_bytes, confidence_threshold=0.5)
    
    # 2. 포즈 추정
    pose_results = run_pose_estimation(image_bytes, confidence_threshold=0.7)
    
    # 3. OCR (텍스트 추출)
    ocr_results = run_ocr(image_bytes)
    
    # 4. 하이라이트 분석 큐레이션
    highlights = []
    
    # 인물 및 제스처 감지
    if pose_results:
        highlights.append({"type": "출연자", "desc": f"화면에 출연자가 포착되었습니다."})
        for person in pose_results:
            kps = {kp['part']: kp['y'] for kp in person['keypoints']}
            if ('왼손목' in kps and '코' in kps and kps['왼손목'] < kps['코']) or \
               ('오른손목' in kps and '코' in kps and kps['오른손목'] < kps['코']):
                highlights.append({"type": "하이라이트", "desc": "큰 제스처가 감지되었습니다. (편집 포인트)"})

    # 객체 및 키워드
    items = [res['class'] for res in detect_results]
    if items:
        highlights.append({"type": "소품", "desc": f"소품 감지: {', '.join(set(items))}"})

    if ocr_results:
        texts = [res['text'] for res in ocr_results if len(res['text']) > 1]
        if texts:
            highlights.append({"type": "자막", "desc": f"텍스트 포착: '{texts[0]}'"})

    return {
        "is_highlight": len(highlights) >= 2,
        "summary": highlights,
        "stats": {
            "objects": len(detect_results),
            "persons": len(pose_results),
            "texts": len(ocr_results)
        }
    }
