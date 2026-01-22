from pathlib import Path
from ultralytics import YOLO

Path("models").mkdir(parents=True, exist_ok=True)
print("Loading YOLOv8 base model...")
model = YOLO("yolov8n.pt")
model.save("models/yolo_v8_smartvision.pt")
print("✅ Saved models/yolo_v8_smartvision.pt")