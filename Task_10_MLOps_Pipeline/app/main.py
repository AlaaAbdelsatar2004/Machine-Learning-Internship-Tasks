from pathlib import Path
import tempfile
import os

from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO

# app/main.py → parent = app → parent.parent = Task_10_MLOps_Pipeline
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "traffic_sign_best.pt"

print("MODEL_PATH =", MODEL_PATH)
print("EXISTS     =", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

app = FastAPI(
    title="Traffic Sign Detection API",
    description="API for traffic sign detection using YOLOv8",
    version="1.0.0",
)

@app.get("/")
def home():
    return {"message": "Traffic Sign Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Validate file type
        allowed_types = ["image/jpeg", "image/png"]

        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail="Only JPG and PNG images are supported."
            )

        # Read uploaded file
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Save temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg"
        ) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        try:
            # Run YOLO inference
            results = model.predict(
                source=tmp_path,
                conf=0.25
            )
        finally:
            # Always delete temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        # Prepare detections
        detections = []

        for result in results:
            for box in result.boxes:

                class_id = int(box.cls[0])

                detections.append({
                    "class_id": class_id,
                    "class_name": result.names[class_id],
                    "confidence": round(
                        float(box.conf[0]), 4
                    ),
                    "bbox": [
                        round(float(x), 2)
                        for x in box.xyxy[0]
                    ]
                })

        return {
            "status": "success",
            "filename": file.filename,
            "num_detections": len(detections),
            "detections": detections
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )