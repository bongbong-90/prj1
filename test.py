"""
GPU 이미지 분류 테스트 스크립트
- 모델: MobileNetV2 (경량 대표 모델)
- 데이터셋: ImageNet pretrained
- 테스트 이미지: PyTorch 샘플 이미지 (인터넷에서 다운로드)
"""

import sys
import io
import os

# Windows 콘솔 UTF-8 출력 설정
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import urllib.request
import json
import time
import os


def print_separator(title: str = ""):
    """구분선 출력"""
    print(f"\n{'='*60}")
    if title:
        print(f"  {title}")
        print(f"{'='*60}")


def check_gpu_info():
    """GPU 환경 정보 출력"""
    print_separator("GPU 환경 정보")

    print(f"  PyTorch 버전     : {torch.__version__}")
    print(f"  CUDA 사용 가능   : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  CUDA 버전        : {torch.version.cuda}")
        print(f"  cuDNN 버전       : {torch.backends.cudnn.version()}")
        print(f"  GPU 개수         : {torch.cuda.device_count()}")

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_total = props.total_memory / (1024 ** 3)
            print(f"\n  [GPU {i}] {props.name}")
            print(f"    - 컴퓨팅 능력  : {props.major}.{props.minor}")
            print(f"    - 총 메모리    : {mem_total:.2f} GB")
            print(f"    - SM 개수      : {props.multi_processor_count}")
    else:
        print("\n  ⚠️  CUDA를 사용할 수 없습니다. CPU로 실행합니다.")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def download_imagenet_labels():
    """ImageNet 클래스 레이블 다운로드"""
    labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    labels_path = os.path.join(os.path.dirname(__file__), "imagenet_labels.json")

    if not os.path.exists(labels_path):
        print("  ImageNet 레이블 다운로드 중...")
        urllib.request.urlretrieve(labels_url, labels_path)

    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    return labels


def download_sample_image():
    """테스트용 샘플 이미지 다운로드 (골든 리트리버)"""
    img_urls = [
        "https://github.com/pytorch/hub/raw/master/images/dog.jpg",
        "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg",
    ]
    img_path = os.path.join(os.path.dirname(__file__), "sample_image.jpg")

    if not os.path.exists(img_path):
        print("  샘플 이미지 다운로드 중...")
        for url in img_urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req) as response:
                    with open(img_path, "wb") as f:
                        f.write(response.read())
                break
            except Exception as e:
                print(f"    다운로드 실패 ({url}): {e}")
                continue
        else:
            # 모든 URL 실패 시 랜덤 이미지 생성
            print("  다운로드 실패. 랜덤 테스트 이미지를 생성합니다.")
            img = Image.fromarray(
                (torch.randn(224, 224, 3).numpy() * 255).clip(0, 255).astype("uint8")
            )
            img.save(img_path)

    return img_path


def load_model(device):
    """MobileNetV2 모델 로드"""
    print_separator("모델 로드")
    print("  모델: MobileNetV2 (ImageNet pretrained)")

    start = time.time()
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    load_time = time.time() - start
    print(f"  모델 로드 시간   : {load_time:.3f}초")

    # GPU로 전송
    start = time.time()
    model = model.to(device)
    transfer_time = time.time() - start
    print(f"  GPU 전송 시간    : {transfer_time:.3f}초")
    print(f"  실행 디바이스    : {device}")

    # 평가 모드
    model.eval()

    # 모델 파라미터 수
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터 수   : {total_params:,} ({total_params / 1e6:.1f}M)")

    return model


def preprocess_image(image_path, device):
    """이미지 전처리 (ImageNet 기준)"""
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    img = Image.open(image_path).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    return img, img_tensor


def run_inference(model, img_tensor, labels, device):
    """추론 실행 및 결과 출력"""
    print_separator("추론 실행")

    # 워밍업 (첫 실행은 느릴 수 있음)
    print("  워밍업 실행 중...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(img_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # 실제 추론 (100회 반복하여 평균 측정)
    num_runs = 100
    print(f"  추론 {num_runs}회 반복 측정 중...")

    start = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            output = model(img_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_time = time.time() - start
    avg_time = total_time / num_runs

    print(f"\n  [추론 성능]")
    print(f"    - 총 소요 시간   : {total_time:.3f}초 ({num_runs}회)")
    print(f"    - 평균 추론 시간 : {avg_time * 1000:.2f}ms")
    print(f"    - 처리량 (FPS)   : {1.0 / avg_time:.1f} images/sec")

    # Top-5 예측 결과
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_idx = torch.topk(probabilities, 5)

    print_separator("Top-5 예측 결과")
    for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx)):
        label = labels[idx.item()]
        bar = "█" * int(prob.item() * 30)
        print(f"  {i+1}. {label:<25s} {prob.item()*100:6.2f}%  {bar}")


def run_gpu_benchmark(device):
    """간단한 GPU 벤치마크"""
    if device.type != "cuda":
        return

    print_separator("GPU 벤치마크 (행렬 연산)")

    sizes = [1024, 2048, 4096]
    for size in sizes:
        a = torch.randn(size, size, device=device)
        b = torch.randn(size, size, device=device)

        torch.cuda.synchronize()
        start = time.time()

        for _ in range(10):
            c = torch.matmul(a, b)

        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 10

        gflops = (2 * size**3) / (elapsed * 1e9)
        print(f"  {size}x{size} 행렬 곱셈 : {elapsed*1000:.2f}ms  ({gflops:.1f} GFLOPS)")

    # GPU 메모리 사용량
    mem_allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    mem_reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    print(f"\n  GPU 메모리 사용량")
    print(f"    - 할당됨  : {mem_allocated:.1f} MB")
    print(f"    - 예약됨  : {mem_reserved:.1f} MB")


def main():
    print_separator("GPU 이미지 분류 테스트 (MobileNetV2)")

    # 1. GPU 확인
    device = check_gpu_info()

    # 2. 리소스 다운로드
    print_separator("리소스 준비")
    labels = download_imagenet_labels()
    print(f"  ImageNet 레이블  : {len(labels)}개 클래스")

    image_path = download_sample_image()
    print(f"  샘플 이미지 경로 : {image_path}")

    # 3. 모델 로드
    model = load_model(device)

    # 4. 이미지 전처리
    print_separator("이미지 전처리")
    img, img_tensor = preprocess_image(image_path, device)
    print(f"  원본 이미지 크기 : {img.size}")
    print(f"  입력 텐서 크기   : {img_tensor.shape}")
    print(f"  입력 텐서 디바이스: {img_tensor.device}")

    # 5. 추론 실행
    run_inference(model, img_tensor, labels, device)

    # 6. GPU 벤치마크
    run_gpu_benchmark(device)

    print_separator("테스트 완료!")
    print()


if __name__ == "__main__":
    main()