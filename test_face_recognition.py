import argparse
import torch
import time
import ssl
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

ssl._create_default_https_context = ssl._create_unverified_context

def get_args():
    parser = argparse.ArgumentParser(description="얼굴 인식 유사도 측정 테스트")
    parser.add_argument("--img1", type=str, required=True, help="첫 번째 이미지 경로")
    parser.add_argument("--img2", type=str, required=True, help="두 번째 이미지 경로")
    parser.add_argument("--threshold", type=float, default=0.7, help="유사도 임계값 (기본값: 0.7)")
    return parser.parse_args()

def calculate_similarity(tensor1, tensor2):
    # 코사인 유사도 계산
    cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
    similarity = cos(tensor1, tensor2)
    return similarity.item()

def main():
    args = get_args()
    
    # GPU 사용 여부 확인
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"[*] 사용 중인 장치: {device}")

    try:
        # 모델 로드 (최초 실행 시 pretrained weights(약 91MB)를 다운로드할 수 있습니다.)
        print("[*] 모델을 로드하는 중입니다... (최초 실행 시 가중치 다운로드로 시간이 걸릴 수 있습니다.)")
        mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device)
        resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    except Exception as e:
        print(f"[!] 모델 로드 오류: {e}")
        return

    try:
        # 이미지 로드
        img1 = Image.open(args.img1).convert('RGB')
        img2 = Image.open(args.img2).convert('RGB')
    except Exception as e:
        print(f"[!] 이미지 로드 오류: {e}")
        return

    # 얼굴 검출 및 크롭
    print("[*] 얼굴을 검출하고 특징을 추출합니다...")
    start_time = time.time()
    
    try:
        face1 = mtcnn(img1)
        face2 = mtcnn(img2)
    except Exception as e:
        print(f"[!] MTCNN 검출 중 오류: {e}")
        return

    if face1 is None:
        print(f"[!] '{args.img1}' 에서 얼굴을 찾지 못했습니다.")
        return
    if face2 is None:
        print(f"[!] '{args.img2}' 에서 얼굴을 찾지 못했습니다.")
        return

    print("[*] 얼굴 특징 벡터(Embedding)를 추출합니다...")
    # 특징 벡터를 추출하기 위해 차원 추가 (batch 차원: 1)
    face1_tensor = face1.unsqueeze(0).to(device)
    face2_tensor = face2.unsqueeze(0).to(device)

    with torch.no_grad():
        emb1 = resnet(face1_tensor)
        emb2 = resnet(face2_tensor)

    # 유사도 계산
    similarity = calculate_similarity(emb1, emb2)
    
    elapsed_time = time.time() - start_time

    # 출력
    print("\n" + "=" * 50)
    print("                [ 결과 보고서 ]")
    print("=" * 50)
    print(f"- 이미지 1     : {args.img1}")
    print(f"- 이미지 2     : {args.img2}")
    print(f"- 유사도(코사인): {similarity:.4f}")
    print(f"- 설정 임계값   : {args.threshold}")
    print("-" * 50)
    
    if similarity >= args.threshold:
        print("=> [판별] 두 이미지는 **동일 인물**입니다 느낌표!")
    else:
        print("=> [판별] 두 이미지는 **다른 인물**입니다.")
        
    print("-" * 50)
    print(f"- 연산 소요 시간: {elapsed_time:.3f} 초")
    print("=" * 50 + "\n")

if __name__ == '__main__':
    main()
