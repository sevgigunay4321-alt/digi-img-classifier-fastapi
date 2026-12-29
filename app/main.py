import io
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from app.model import classify

app = FastAPI(title="Image Classifier API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir görüntü yükleyin.")

    raw_bytes = file.file.read()
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Görüntü okunamadı.") from exc

    label, confidence = classify(image)
    return {
        "filename": file.filename,
        "prediction": label,
        "confidence": confidence,
    }
