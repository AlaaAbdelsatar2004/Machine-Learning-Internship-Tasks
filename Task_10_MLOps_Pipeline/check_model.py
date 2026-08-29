from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "traffic_sign_best.pt"

print("Model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Number of classes:", len(model.names))
print("Classes:", model.names)