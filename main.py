from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
import ml_models

app = FastAPI(title="Deep Learning Multimodel API", 
              description="5개의 딥러닝 모델(이미지 분류, 객체 탐지, 얼굴 유사도, OCR, 포즈 추정)을 하나의 API 서버에서 제공합니다.")

@app.get("/")
def root():
    return {"message": "Welcome to DL Multimodel API. Visit /docs for Swagger UI."}

templates = Jinja2Templates(directory="templates")

@app.get("/detect-ui", summary="객체 탐지 프론트엔드 UI")
async def detect_ui(request: Request):
    """
    객체 탐지(Faster R-CNN) 모델을 테스트하고 시각화해볼 수 있는 웹 UI를 반환합니다.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/streamer-ui", summary="편집 도우미 프론트엔드 UI")
async def streamer_ui(request: Request):
    """
    1인 미디어 통합 편집 도우미 UI를 반환합니다.
    """
    return templates.TemplateResponse("streamer.html", {"request": request})

@app.post("/api/classify", summary="이미지 분류 (MobileNetV2)")
async def classify_image(file: UploadFile = File(...)):
    """
    이미지를 업로드받아 MobileNetV2 모델로 분류하고 Top-5 결과를 반환합니다.
    """
    contents = await file.read()
    try:
        results = ml_models.run_classification(contents)
        return JSONResponse(content={"results": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/detect", summary="객체 탐지 (Faster R-CNN)")
async def detect_objects(file: UploadFile = File(...), confidence_threshold: float = Form(0.5)):
    """
    이미지를 업로드받아 Faster R-CNN 모델로 객체를 탐지하고 결과를 반환합니다.
    """
    pass
        
    contents = await file.read()
    try:
        results = ml_models.run_detection(contents, confidence_threshold)
        return JSONResponse(content={"num_objects": len(results), "results": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/face-compare", summary="얼굴 유사도 비교 (MTCNN & ResNet)")
async def compare_faces(file1: UploadFile = File(...), file2: UploadFile = File(...), threshold: float = Form(0.7)):
    """
    두 개의 이미지를 업로드받아 MTCNN으로 얼굴을 찾고 ResNet으로 유사성 검사를 수행합니다.
    """
    contents1 = await file1.read()
    contents2 = await file2.read()
    
    try:
        results = ml_models.run_face_compare(contents1, contents2, threshold)
        if "error" in results:
            raise HTTPException(status_code=400, detail=results["error"])
        return JSONResponse(content=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ocr", summary="텍스트 인식 (EasyOCR)")
async def perform_ocr(file: UploadFile = File(...)):
    """
    이미지를 업로드받아 EasyOCR로 텍스트를 추출해 반환합니다. (한국어, 영어 지원)
    """
    pass
        
    contents = await file.read()
    try:
        results = ml_models.run_ocr(contents)
        return JSONResponse(content={"num_texts": len(results), "results": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/pose", summary="포즈(자세) 추정 (KeypointRCNN)")
async def pose_estimation(file: UploadFile = File(...), confidence_threshold: float = Form(0.7), keypoint_threshold: float = Form(0.5)):
    """
    포즈 추정을 통해 이미지 내 인물들의 17개 관절 좌표를 예측합니다.
    """
    pass
        
    contents = await file.read()
    try:
        results = ml_models.run_pose_estimation(contents, confidence_threshold, keypoint_threshold)
        return JSONResponse(content={"num_people": len(results), "results": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/streamer-assist", summary="통합 편집 도우미 분석")
async def streamer_assist(file: UploadFile = File(...)):
    """
    이미지 한 장으로 인물, 제스처, 소품, 텍스트를 모두 분석하여 편집 포인트를 제안합니다.
    """
    contents = await file.read()
    try:
        results = ml_models.run_streamer_assist(contents)
        return JSONResponse(content=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
