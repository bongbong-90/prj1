import os
import argparse
import requests
import easyocr
import cv2
import numpy as np
import sys
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
sys.stdout.reconfigure(encoding='utf-8')
from PIL import ImageFont, ImageDraw, Image

def download_sample_image(save_path):
    # 한글 텍스트가 명확하게 포함된 위키백과 한국어 로고 이미지를 다운로드
    url = "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/korean.png"
    print(f"[*] 한글 샘플 이미지 다운로드 중: {url}")
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    with open(save_path, 'wb') as f:
        f.write(response.content)
    print(f"[*] 샘플 저장 완료: {save_path}")
    return save_path

def main():
    parser = argparse.ArgumentParser(description='EasyOCR 가벼운 한글 모델 테스트')
    parser.add_argument('--image', type=str, default='sample_korean.png', help='테스트할 이미지 파일 경로')
    parser.add_argument('--output', type=str, default='ocr_result.jpg', help='결과 저장 이미지 파일 경로')
    args = parser.parse_args()

    # 이미지 파일이 없으면 다운로드
    if not os.path.exists(args.image):
        download_sample_image(args.image)
        
    # OCR 리더 초기화 (한국어, 영어 지원)
    # 첫 실행 시 관련 모델 파라미터를 자동으로 다운로드 받습니다.
    print("[*] EasyOCR 모델 로딩 중 (Ko/En)...")
    reader = easyocr.Reader(['ko', 'en'])

    # 이미지 읽기 및 추론
    print(f"\n[*] [{args.image}] 분해 및 텍스트 추출 중...")
    results = reader.readtext(args.image)
    
    # OpenCV 기본은 한글 출력을 잘 지원하지 않으므로 PIL 라이브러리를 사용해 한글 시각화
    font_path = "C:/Windows/Fonts/malgun.ttf" # Windows 맑은 고딕
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/gulim.ttc" # Fallback: 굴림
        
    try:
        font = ImageFont.truetype(font_path, 20)
    except IOError:
        print(f"[-] 경고: 시스템에서 폰트를 찾을 수 없어 한글 깨짐이 발생할 수 있습니다.")
        font = ImageFont.load_default()

    image_cv = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image_cv is None:
        raise ValueError(f"[-] 이미지를 불러올 수 없습니다: {args.image}")
        
    image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)

    print("\n========= OCR 분석 결과 =========")
    for (bbox, text, prob) in results:
        print(f"인식 텍스트: '{text}' (정확도 확률: {prob:.4f})")
        
        # 바운딩 박스 꼭짓점 4개 (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
        (tl, tr, br, bl) = bbox
        tl = (int(tl[0]), int(tl[1]))
        tr = (int(tr[0]), int(tr[1]))
        br = (int(br[0]), int(br[1]))
        bl = (int(bl[0]), int(bl[1]))
        
        # 초록색 테두리로 바운딩 박스 그리기
        draw.polygon([tl, tr, br, bl], outline=(0, 255, 0), width=3)
        
        text_origin = (tl[0], tl[1] - 25)
        
        # 텍스트 가독성을 위해 흰색 반투명 배경을 깔기
        try:
            txt_bbox = draw.textbbox(text_origin, text, font=font)
            draw.rectangle(txt_bbox, fill=(255, 255, 255, 180))
        except AttributeError:
            pass
            
        # 인식된 텍스트 그리기 (붉은색)
        draw.text(text_origin, f"{text}", font=font, fill=(255, 0, 0))
    print("=================================")

    # 최종 결과물 화면 저장
    result_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.output, result_cv)
    print(f"\n[*] 시각화가 완료되었습니다. 파일 저장 위치: {os.path.abspath(args.output)}")

if __name__ == '__main__':
    main()
