from ultralytics import YOLO
import torch
from pathlib import Path
import shutil
import sys

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    model = YOLO('yolov8n.pt')
    model.train(data='config/data.yaml', epochs=50, imgsz=640, name='yolo_v8_smartvision', device=device)

    src = Path('runs') / 'detect' / 'yolo_v8_smartvision' / 'weights' / 'best.pt'
    dst = Path('models') / 'yolo_v8_smartvision.pt'
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy(src, dst)
        print(f'Weights copied to {dst}')
    else:
        print(f'Best weights not found at {src}', file=sys.stderr)
        print('Check training output in runs/detect/yolo_v8_smartvision/weights/', file=sys.stderr)

if __name__ == "__main__":
    main()