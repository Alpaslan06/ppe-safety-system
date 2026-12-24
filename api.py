import io
import platform
from PIL import Image
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query
from src.detector import PPESafetyDetector

app = FastAPI(
    title="PPE Safety Detection API",
    description="TensorRT / PyTorch destekli gerçek zamanlı İş Güvenliği (PPE) tespit servisi",
    version="1.0.0"
)

# Windows'ta derlenen .engine dosyası Linux Docker içinde çalışmayacağı için işletim sistemine göre akıllı seçim yapıyoruz
if platform.system() == "Windows" and Path("models/best_yolo26s.engine").exists():
    DEFAULT_MODEL = "models/best_yolo26s.engine"
else:
    DEFAULT_MODEL = "models/best_yolo26s.pt"

detector = PPESafetyDetector(DEFAULT_MODEL)

@app.get("/")
def health_check():
    return {"status": "active", "platform": platform.system(), "loaded_model": DEFAULT_MODEL}

@app.post("/predict")
async def predict_ppe(
    file: UploadFile = File(...),
    conf: float = Query(0.55, ge=0.1, le=1.0, description="Güven eşiği")
):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    _, detections = detector.predict_image(image, conf=conf, use_cam=False)

    violation_classes = {"no_helmet", "no_vest", "no_goggle", "no_gloves", "no_boots"}
    violations = [d for d in detections if d["nesne"] in violation_classes]

    return {
        "filename": file.filename,
        "model_used": DEFAULT_MODEL,
        "total_objects": len(detections),
        "has_violation": len(violations) > 0,
        "violations": violations,
        "all_detections": detections
    }
