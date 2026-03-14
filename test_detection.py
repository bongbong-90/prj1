"""
GPU Object Detection 테스트 스크립트
- 모델: Faster R-CNN (MobileNetV3-Large 백본) - 경량 탐지 모델
- 데이터셋: COCO pretrained (80개 클래스)
- 시각화: 바운딩 박스 + 클래스 라벨 + 신뢰도 표시
"""

import sys
import io
import os

# Windows 콘솔 UTF-8 출력 설정
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
from torchvision import models, transforms
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from PIL import Image, ImageDraw, ImageFont
import urllib.request
import time
import colorsys
import random


# COCO 데이터셋 클래스 이름 (91개 중 80개 사용)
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


def print_separator(title: str = ""):
    """구분선 출력"""
    print(f"\n{'='*60}")
    if title:
        print(f"  {title}")
        print(f"{'='*60}")


def generate_colors(num_classes):
    """클래스별 고유 색상 생성"""
    colors = {}
    random.seed(42)
    for i in range(num_classes):
        hue = i / num_classes
        saturation = 0.7 + random.random() * 0.3
        value = 0.7 + random.random() * 0.3
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        colors[i] = (int(r * 255), int(g * 255), int(b * 255))
    return colors


def check_gpu_info():
    """GPU 환경 정보 출력"""
    print_separator("GPU 환경 정보")
    print(f"  PyTorch 버전     : {torch.__version__}")
    print(f"  CUDA 사용 가능   : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  CUDA 버전        : {torch.version.cuda}")
        gpu_name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU              : {gpu_name} ({mem:.1f}GB)")
    else:
        print("  [주의] CUDA 사용 불가. CPU로 실행합니다.")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_sample_image():
    """테스트용 샘플 이미지 다운로드 (사람, 동물 등이 포함된 이미지)"""
    img_urls = [
        "https://github.com/pytorch/hub/raw/master/images/dog.jpg",
        "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    ]
    img_path = os.path.join(os.path.dirname(__file__), "sample_detection.jpg")

    if not os.path.exists(img_path):
        print("  샘플 이미지 다운로드 중...")
        for url in img_urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req) as response:
                    with open(img_path, "wb") as f:
                        f.write(response.read())
                print(f"  다운로드 완료!")
                break
            except Exception as e:
                print(f"    시도 실패: {e}")
                continue
        else:
            # 다운로드 실패 시 기존 이미지 사용
            fallback = os.path.join(os.path.dirname(__file__), "sample_image.jpg")
            if os.path.exists(fallback):
                import shutil
                shutil.copy(fallback, img_path)
                print("  기존 샘플 이미지를 사용합니다.")
            else:
                raise RuntimeError("테스트 이미지를 준비할 수 없습니다.")

    return img_path


def load_model(device):
    """Faster R-CNN (MobileNetV3) 모델 로드"""
    print_separator("모델 로드")
    print("  모델: Faster R-CNN (MobileNetV3-Large FPN)")
    print("  학습 데이터: COCO (80개 클래스)")

    start = time.time()
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    load_time = time.time() - start
    print(f"  모델 로드 시간   : {load_time:.3f}초")

    start = time.time()
    model = model.to(device)
    transfer_time = time.time() - start
    print(f"  GPU 전송 시간    : {transfer_time:.3f}초")

    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터 수   : {total_params:,} ({total_params / 1e6:.1f}M)")
    print(f"  실행 디바이스    : {device}")

    return model


def run_detection(model, image_path, device, confidence_threshold=0.5):
    """Object Detection 실행"""
    print_separator("Object Detection 실행")

    # 이미지 로드 및 전처리
    img = Image.open(image_path).convert("RGB")
    print(f"  입력 이미지 크기 : {img.size[0]} x {img.size[1]}")

    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    print(f"  입력 텐서 크기   : {img_tensor.shape}")
    print(f"  신뢰도 임계값    : {confidence_threshold}")

    # 워밍업
    print("  워밍업 실행 중...")
    with torch.no_grad():
        for _ in range(3):
            _ = model(img_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 추론
    print("  추론 실행 중...")
    start = time.time()
    with torch.no_grad():
        predictions = model(img_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_time = time.time() - start

    prediction = predictions[0]

    # 결과 필터링 (신뢰도 임계값 이상)
    boxes = prediction['boxes'].cpu()
    labels = prediction['labels'].cpu()
    scores = prediction['scores'].cpu()

    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    print(f"\n  [탐지 결과]")
    print(f"    - 추론 시간        : {inference_time * 1000:.2f}ms")
    print(f"    - 전체 탐지 수     : {len(prediction['boxes'])}")
    print(f"    - 필터링 후 탐지 수: {len(boxes)} (>= {confidence_threshold*100:.0f}%)")

    # 탐지된 객체 목록 출력
    if len(boxes) > 0:
        print_separator("탐지된 객체 목록")
        print(f"  {'#':<4} {'클래스':<20} {'신뢰도':>8}  {'위치 (x1, y1, x2, y2)'}")
        print(f"  {'-'*70}")
        for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            class_name = COCO_CLASSES[label.item()]
            x1, y1, x2, y2 = box.int().tolist()
            bar = "#" * int(score.item() * 20)
            print(f"  {i+1:<4} {class_name:<20} {score.item()*100:6.1f}%   ({x1}, {y1}, {x2}, {y2})  {bar}")

    return img, boxes, labels, scores, inference_time


def visualize_results(img, boxes, labels, scores, output_path):
    """탐지 결과 시각화"""
    print_separator("결과 시각화")

    draw = ImageDraw.Draw(img)
    colors = generate_colors(len(COCO_CLASSES))

    # 폰트 설정 (시스템 폰트 사용 시도)
    font_size = max(14, int(min(img.size) * 0.02))
    font_small = max(12, int(min(img.size) * 0.015))

    try:
        # Windows 시스템 폰트
        font_paths = [
            "C:/Windows/Fonts/malgun.ttf",      # 맑은 고딕
            "C:/Windows/Fonts/arial.ttf",        # Arial
            "C:/Windows/Fonts/segoeui.ttf",      # Segoe UI
        ]
        font = None
        font_label = None
        for fp in font_paths:
            if os.path.exists(fp):
                font = ImageFont.truetype(fp, font_size)
                font_label = ImageFont.truetype(fp, font_small)
                break
        if font is None:
            font = ImageFont.load_default()
            font_label = font
    except Exception:
        font = ImageFont.load_default()
        font_label = font

    for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        class_id = label.item()
        class_name = COCO_CLASSES[class_id]
        confidence = score.item()
        color = colors[class_id]

        x1, y1, x2, y2 = box.int().tolist()

        # 바운딩 박스 그리기 (두꺼운 선)
        line_width = max(2, int(min(img.size) * 0.003))
        for w in range(line_width):
            draw.rectangle([x1 - w, y1 - w, x2 + w, y2 + w], outline=color)

        # 라벨 텍스트
        text = f"{class_name} {confidence*100:.1f}%"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        padding = 4
        label_bg_y1 = max(0, y1 - text_h - padding * 2)
        label_bg_y2 = max(text_h + padding * 2, y1)

        # 라벨 배경
        draw.rectangle(
            [x1, label_bg_y1, x1 + text_w + padding * 2, label_bg_y2],
            fill=color
        )

        # 라벨 텍스트 (검정/흰색 자동 선택)
        brightness = (color[0] * 299 + color[1] * 587 + color[2] * 114) / 1000
        text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
        draw.text(
            (x1 + padding, label_bg_y1 + padding),
            text,
            fill=text_color,
            font=font
        )

    # 좌측 상단에 탐지 요약 정보 표시
    summary_lines = [
        f"Detected: {len(boxes)} objects",
        f"Model: Faster R-CNN (MobileNetV3)",
    ]
    y_offset = 10
    for line in summary_lines:
        bbox = draw.textbbox((0, 0), line, font=font_label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([8, y_offset - 2, 12 + tw + 4, y_offset + th + 4], fill=(0, 0, 0, 180))
        draw.text((10, y_offset), line, fill=(0, 255, 100), font=font_label)
        y_offset += th + 8

    # 결과 저장
    img.save(output_path, quality=95)
    print(f"  결과 이미지 저장 : {output_path}")
    print(f"  이미지 크기      : {img.size[0]} x {img.size[1]}")
    print(f"  탐지 객체 수     : {len(boxes)}개")

    return output_path


def main():
    print_separator("GPU Object Detection 테스트 (Faster R-CNN)")

    # 1. GPU 확인
    device = check_gpu_info()

    # 2. 이미지 준비
    print_separator("리소스 준비")
    image_path = download_sample_image()
    print(f"  샘플 이미지 경로 : {image_path}")

    # 3. 모델 로드
    model = load_model(device)

    # 4. Object Detection 실행
    img, boxes, labels, scores, inference_time = run_detection(
        model, image_path, device, confidence_threshold=0.5
    )

    # 5. 시각화 & 저장
    output_path = os.path.join(os.path.dirname(__file__), "detection_result.jpg")
    visualize_results(img, boxes, labels, scores, output_path)

    # 6. 성능 요약
    print_separator("성능 요약")
    if device.type == "cuda":
        mem_used = torch.cuda.memory_allocated() / (1024**2)
        mem_reserved = torch.cuda.memory_reserved() / (1024**2)
        print(f"  GPU 메모리 사용   : {mem_used:.1f} MB (할당) / {mem_reserved:.1f} MB (예약)")
    print(f"  추론 시간         : {inference_time * 1000:.2f}ms")
    print(f"  탐지 객체 수      : {len(boxes)}개")

    print_separator("테스트 완료!")
    print(f"\n  결과 이미지 확인: {output_path}\n")


if __name__ == "__main__":
    main()
