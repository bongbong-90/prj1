"""
GPU Pose Estimation 테스트 스크립트
- 모델: KeypointRCNN (ResNet50 FPN) - 포즈 추정 모델
- 데이터셋: COCO Keypoints pretrained (17개 관절)
- 시각화: 키포인트 + 스켈레톤 + 바운딩 박스
"""

import sys
import io
import os

# Windows 콘솔 UTF-8 출력 설정
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import torch
from torchvision import transforms
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights
from PIL import Image, ImageDraw, ImageFont
import urllib.request
import time


# ============================================================
# COCO 17개 키포인트 정의
# ============================================================
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

KEYPOINT_NAMES_KR = [
    '코', '왼눈', '오른눈', '왼귀', '오른귀',
    '왼어깨', '오른어깨', '왼팔꿈치', '오른팔꿈치',
    '왼손목', '오른손목', '왼엉덩이', '오른엉덩이',
    '왼무릎', '오른무릎', '왼발목', '오른발목'
]

# 스켈레톤 연결 (관절 인덱스 쌍, 19개)
SKELETON = [
    (0, 1), (0, 2),        # 코 - 왼눈, 코 - 오른눈
    (1, 3), (2, 4),        # 왼눈 - 왼귀, 오른눈 - 오른귀
    (5, 6),                # 왼어깨 - 오른어깨
    (5, 7), (7, 9),        # 왼어깨 - 왼팔꿈치 - 왼손목
    (6, 8), (8, 10),       # 오른어깨 - 오른팔꿈치 - 오른손목
    (5, 11), (6, 12),      # 왼어깨 - 왼엉덩이, 오른어깨 - 오른엉덩이
    (11, 12),              # 왼엉덩이 - 오른엉덩이
    (11, 13), (13, 15),    # 왼엉덩이 - 왼무릎 - 왼발목
    (12, 14), (14, 16),    # 오른엉덩이 - 오른무릎 - 오른발목
    (0, 5), (0, 6),        # 코 - 왼어깨, 코 - 오른어깨 (추가 연결)
]

# 키포인트 색상 (관절별)
KEYPOINT_COLORS = [
    (0, 255, 0),      # 코 - 초록
    (0, 200, 0),      # 왼눈 - 초록
    (0, 200, 0),      # 오른눈 - 초록
    (0, 150, 0),      # 왼귀 - 초록
    (0, 150, 0),      # 오른귀 - 초록
    (70, 130, 255),   # 왼어깨 - 파랑
    (255, 100, 70),   # 오른어깨 - 빨강
    (50, 110, 235),   # 왼팔꿈치 - 파랑
    (235, 80, 50),    # 오른팔꿈치 - 빨강
    (30, 90, 215),    # 왼손목 - 파랑
    (215, 60, 30),    # 오른손목 - 빨강
    (100, 160, 255),  # 왼엉덩이 - 연파랑
    (255, 140, 100),  # 오른엉덩이 - 연빨강
    (80, 140, 235),   # 왼무릎 - 파랑
    (235, 120, 80),   # 오른무릎 - 빨강
    (60, 120, 215),   # 왼발목 - 파랑
    (215, 100, 60),   # 오른발목 - 빨강
]

# 스켈레톤 연결선 색상
SKELETON_COLORS = [
    (0, 220, 0), (0, 220, 0),              # 얼굴
    (0, 180, 0), (0, 180, 0),              # 얼굴-귀
    (200, 200, 0),                          # 어깨 연결 (노랑)
    (70, 130, 255), (50, 110, 235),         # 왼팔 (파랑)
    (255, 100, 70), (235, 80, 50),          # 오른팔 (빨강)
    (100, 160, 255), (255, 140, 100),       # 몸통 좌우
    (200, 200, 0),                          # 엉덩이 연결 (노랑)
    (80, 140, 235), (60, 120, 215),         # 왼다리 (파랑)
    (235, 120, 80), (215, 100, 60),         # 오른다리 (빨강)
    (150, 220, 150), (220, 150, 150),       # 코-어깨 연결
]


def print_separator(title: str = ""):
    """구분선 출력"""
    print(f"\n{'='*60}")
    if title:
        print(f"  {title}")
        print(f"{'='*60}")


def parse_args():
    """커맨드라인 인자 파싱"""
    parser = argparse.ArgumentParser(
        description="GPU Pose Estimation 테스트 (KeypointRCNN MobileNetV3)"
    )
    parser.add_argument(
        '--image', type=str, default=None,
        help='입력 이미지 경로 (미입력 시 샘플 이미지 자동 다운로드)'
    )
    parser.add_argument(
        '--confidence', type=float, default=0.7,
        help='사람 탐지 신뢰도 임계값 (기본값: 0.7)'
    )
    parser.add_argument(
        '--keypoint-threshold', type=float, default=0.5,
        help='키포인트 신뢰도 임계값 (기본값: 0.5)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='결과 이미지 저장 경로 (기본값: pose_result.jpg)'
    )
    return parser.parse_args()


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
    """사람이 포함된 테스트용 샘플 이미지 다운로드"""
    img_urls = [
        # 사람이 포함된 공개 테스트 이미지들
        "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
        "https://github.com/pytorch/hub/raw/master/images/dog.jpg",
    ]
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_pose.jpg")

    if not os.path.exists(img_path):
        print("  샘플 이미지 다운로드 중...")

        # 사람 이미지를 위해 다른 URL 먼저 시도
        person_urls = [
            "https://ultralytics.com/images/bus.jpg",
        ] + img_urls

        for url in person_urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=10) as response:
                    with open(img_path, "wb") as f:
                        f.write(response.read())
                print(f"  다운로드 완료: {url.split('/')[-1]}")
                break
            except Exception as e:
                print(f"    시도 실패: {e}")
                continue
        else:
            # 모든 URL 실패 시: 사람 실루엣 모양의 테스트 이미지 생성
            print("  다운로드 실패. 테스트용 더미 이미지를 생성합니다.")
            import numpy as np
            dummy = Image.new("RGB", (640, 480), (200, 200, 200))
            draw_d = ImageDraw.Draw(dummy)
            # 간단한 사람 형태 그리기
            draw_d.ellipse([290, 50, 350, 110], fill=(150, 100, 80))   # 머리
            draw_d.rectangle([300, 110, 340, 250], fill=(80, 80, 180))  # 몸통
            draw_d.rectangle([300, 250, 320, 400], fill=(60, 60, 120))  # 왼다리
            draw_d.rectangle([320, 250, 340, 400], fill=(60, 60, 120))  # 오른다리
            draw_d.rectangle([270, 120, 300, 200], fill=(80, 80, 180))  # 왼팔
            draw_d.rectangle([340, 120, 370, 200], fill=(80, 80, 180))  # 오른팔
            dummy.save(img_path)

    return img_path


def load_model(device):
    """KeypointRCNN (MobileNetV3) 모델 로드"""
    print_separator("모델 로드")
    print("  모델: KeypointRCNN (ResNet50 FPN)")
    print("  학습 데이터: COCO Keypoints (17개 관절)")

    start = time.time()
    weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
    model = keypointrcnn_resnet50_fpn(weights=weights)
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


def run_pose_estimation(model, image_path, device, confidence_threshold=0.7, kp_threshold=0.5):
    """Pose Estimation 추론 실행"""
    print_separator("Pose Estimation 실행")

    # 이미지 로드 및 전처리
    img = Image.open(image_path).convert("RGB")
    print(f"  입력 이미지 크기 : {img.size[0]} x {img.size[1]}")

    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    print(f"  입력 텐서 크기   : {img_tensor.shape}")
    print(f"  사람 탐지 임계값 : {confidence_threshold}")
    print(f"  키포인트 임계값  : {kp_threshold}")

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

    # 결과 필터링
    boxes = prediction['boxes'].cpu()
    scores = prediction['scores'].cpu()
    keypoints = prediction['keypoints'].cpu()           # [N, 17, 3] (x, y, score)
    keypoints_scores = prediction['keypoints_scores'].cpu()  # [N, 17]

    mask = scores >= confidence_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    keypoints = keypoints[mask]
    keypoints_scores = keypoints_scores[mask]

    print(f"\n  [탐지 결과]")
    print(f"    - 추론 시간        : {inference_time * 1000:.2f}ms")
    print(f"    - 전체 탐지 수     : {len(prediction['boxes'])}")
    print(f"    - 필터링 후 사람 수: {len(boxes)}명 (>= {confidence_threshold*100:.0f}%)")

    # 사람별 키포인트 상세 출력
    if len(boxes) > 0:
        print_separator("탐지된 사람별 키포인트")
        for i in range(len(boxes)):
            score = scores[i].item()
            kps = keypoints[i]  # [17, 3]
            kps_scores = keypoints_scores[i]  # [17]

            print(f"\n  [Person {i+1}] 신뢰도: {score*100:.1f}%")
            x1, y1, x2, y2 = boxes[i].int().tolist()
            print(f"    바운딩 박스: ({x1}, {y1}) - ({x2}, {y2})")

            valid_count = 0
            for j in range(17):
                x, y, v = kps[j].tolist()
                kp_score = kps_scores[j].item()
                if kp_score >= kp_threshold:
                    valid_count += 1
                    status = "O"
                else:
                    status = "X"
                print(f"    {status} {KEYPOINT_NAMES_KR[j]:<8s} ({KEYPOINT_NAMES[j]:<16s}): "
                      f"({int(x):>4d}, {int(y):>4d})  conf={kp_score:.2f}")
            print(f"    유효 키포인트: {valid_count}/17")

    return img, boxes, scores, keypoints, keypoints_scores, inference_time


def visualize_pose(img, boxes, scores, keypoints, keypoints_scores,
                   kp_threshold=0.5, output_path="pose_result.jpg"):
    """Pose Estimation 결과 시각화"""
    print_separator("결과 시각화")

    draw = ImageDraw.Draw(img)

    # 폰트 설정
    font_size = max(14, int(min(img.size) * 0.025))
    font_small = max(11, int(min(img.size) * 0.018))
    font = None
    font_label = None

    try:
        font_paths = [
            "C:/Windows/Fonts/malgun.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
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

    # 크기 비례 반지름/두께 계산
    radius = max(4, int(min(img.size) * 0.006))
    line_width = max(2, int(min(img.size) * 0.003))
    skeleton_width = max(2, int(min(img.size) * 0.004))

    for person_idx in range(len(boxes)):
        kps = keypoints[person_idx]            # [17, 3]
        kps_scores = keypoints_scores[person_idx]  # [17]
        score = scores[person_idx].item()

        # 1. 바운딩 박스 그리기
        x1, y1, x2, y2 = boxes[person_idx].int().tolist()
        box_color = (50, 255, 50)
        for w in range(line_width):
            draw.rectangle([x1 - w, y1 - w, x2 + w, y2 + w], outline=box_color)

        # 바운딩 박스 라벨
        label_text = f"Person {person_idx + 1} ({score*100:.1f}%)"
        bbox = draw.textbbox((0, 0), label_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        padding = 4
        label_y1 = max(0, y1 - th - padding * 2)
        label_y2 = max(th + padding * 2, y1)
        draw.rectangle([x1, label_y1, x1 + tw + padding * 2, label_y2], fill=box_color)
        draw.text((x1 + padding, label_y1 + padding), label_text, fill=(0, 0, 0), font=font)

        # 2. 스켈레톤 연결선 그리기 (키포인트보다 먼저 그려서 아래에 위치)
        for sk_idx, (j1, j2) in enumerate(SKELETON):
            if kps_scores[j1] >= kp_threshold and kps_scores[j2] >= kp_threshold:
                x1_sk, y1_sk = int(kps[j1][0]), int(kps[j1][1])
                x2_sk, y2_sk = int(kps[j2][0]), int(kps[j2][1])
                color = SKELETON_COLORS[sk_idx] if sk_idx < len(SKELETON_COLORS) else (200, 200, 200)
                draw.line([(x1_sk, y1_sk), (x2_sk, y2_sk)], fill=color, width=skeleton_width)

        # 3. 키포인트 원 그리기
        for j in range(17):
            if kps_scores[j] >= kp_threshold:
                x, y = int(kps[j][0]), int(kps[j][1])
                color = KEYPOINT_COLORS[j]

                # 외곽선 (검정)
                draw.ellipse(
                    [x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1],
                    fill=(0, 0, 0)
                )
                # 내부 (색상)
                draw.ellipse(
                    [x - radius, y - radius, x + radius, y + radius],
                    fill=color
                )

    # 좌측 상단 요약 정보
    summary_lines = [
        f"Detected: {len(boxes)} person(s)",
        f"Model: KeypointRCNN (ResNet50)",
    ]
    y_offset = 10
    for line in summary_lines:
        bbox = draw.textbbox((0, 0), line, font=font_label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([8, y_offset - 2, 14 + tw, y_offset + th + 4], fill=(0, 0, 0))
        draw.text((10, y_offset), line, fill=(0, 255, 100), font=font_label)
        y_offset += th + 8

    # 범례: 좌측(파랑) / 우측(빨강) 표시
    legend_y = y_offset + 5
    draw.rectangle([8, legend_y - 2, 170, legend_y + 20], fill=(0, 0, 0))
    draw.rectangle([12, legend_y + 2, 22, legend_y + 14], fill=(70, 130, 255))
    draw.text((26, legend_y), "Left", fill=(200, 200, 255), font=font_label)
    draw.rectangle([80, legend_y + 2, 90, legend_y + 14], fill=(255, 100, 70))
    draw.text((94, legend_y), "Right", fill=(255, 200, 200), font=font_label)

    # 결과 저장
    img.save(output_path, quality=95)
    print(f"  결과 이미지 저장 : {output_path}")
    print(f"  이미지 크기      : {img.size[0]} x {img.size[1]}")
    print(f"  탐지 사람 수     : {len(boxes)}명")
    print(f"  키포인트 색상    : 왼쪽=파란색, 오른쪽=빨간색, 얼굴=초록색")

    return output_path


def main():
    args = parse_args()

    print_separator("GPU Pose Estimation 테스트 (KeypointRCNN)")

    # 1. GPU 확인
    device = check_gpu_info()

    # 2. 이미지 준비
    print_separator("리소스 준비")
    if args.image and os.path.exists(args.image):
        image_path = args.image
        print(f"  사용자 이미지    : {image_path}")
    else:
        if args.image:
            print(f"  [주의] 지정한 이미지를 찾을 수 없습니다: {args.image}")
            print(f"  기본 샘플 이미지를 사용합니다.")
        image_path = download_sample_image()
    print(f"  이미지 경로      : {image_path}")

    # 3. 모델 로드
    model = load_model(device)

    # 4. Pose Estimation 실행
    img, boxes, scores, keypoints, keypoints_scores, inference_time = run_pose_estimation(
        model, image_path, device,
        confidence_threshold=args.confidence,
        kp_threshold=args.keypoint_threshold
    )

    # 5. 시각화 & 저장
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_result.jpg")

    visualize_pose(img, boxes, scores, keypoints, keypoints_scores,
                   kp_threshold=args.keypoint_threshold, output_path=output_path)

    # 6. 성능 요약
    print_separator("성능 요약")
    if device.type == "cuda":
        mem_used = torch.cuda.memory_allocated() / (1024**2)
        mem_reserved = torch.cuda.memory_reserved() / (1024**2)
        print(f"  GPU 메모리 사용   : {mem_used:.1f} MB (할당) / {mem_reserved:.1f} MB (예약)")
    print(f"  추론 시간         : {inference_time * 1000:.2f}ms")
    print(f"  탐지 사람 수      : {len(boxes)}명")

    print_separator("테스트 완료!")
    print(f"\n  결과 이미지 확인: {output_path}\n")


if __name__ == "__main__":
    main()
