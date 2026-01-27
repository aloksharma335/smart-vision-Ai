import os
import json
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import numpy as np

# Import 25 selected categories
from src.utils.labels import SMART_VISION_CLASSES

def prepare_directories():
    """Create directory structure for detection and classification"""
    base_dirs = [
        "data/images/train", "data/images/val", "data/images/test",
        "data/labels/train", "data/labels/val", "data/labels/test",
        "data/classification/train", "data/classification/val", "data/classification/test"
    ]
    for d in base_dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        # Create subdirs for classification
        if "classification" in d:
            for cls in SMART_VISION_CLASSES:
                (Path(d) / cls).mkdir(parents=True, exist_ok=True)

def convert_to_yolo(bbox, img_w, img_h):
    """
    Convert COCO bbox [x, y, w, h] to YOLO [x_center, y_center, w, h] normalized
    """
    x, y, w, h = bbox
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    return [x_center, y_center, w_norm, h_norm]

def prepare_data():
    """Download and prepare COCO subset for SmartVision AI"""
    prepare_directories()
    
    print("🚀 Downloading COCO dataset (streaming mode)...")
    ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
    
    # Track images per class for balanced dataset (100 per class total goal)
    class_counts = {cls: 0 for cls in SMART_VISION_CLASSES}
    total_target = 2500
    collected = 0
    
    # Mapping COCO class names to our 0-24 index
    class_map = {cls: i for i, cls in enumerate(SMART_VISION_CLASSES)}
    
    print(f"📊 Filtering for {len(SMART_VISION_CLASSES)} target classes...")
    
    for sample in ds:
        if collected >= total_target:
            break
            
        img = sample['image']
        w, h = img.size
        objs = sample.get('objects', {})
        
        # Filter objects to only those in our target 25 classes
        valid_objs = []
        for i in range(len(objs.get('category', []))):
            cat_name = objs['category'][i].lower()
            if cat_name in class_map:
                valid_objs.append({
                    'id': class_map[cat_name],
                    'name': cat_name,
                    'bbox': objs['bbox'][i]
                })
        
        if not valid_objs:
            continue
            
        # Determine split (70/15/15)
        if collected < int(total_target * 0.7):
            split = 'train'
        elif collected < int(total_target * 0.85):
            split = 'val'
        else:
            split = 'test'
            
        # Save detection image
        img_name = f"image_{collected:04d}.jpg"
        img_path = Path(f"data/images/{split}/{img_name}")
        img.save(img_path)
        
        # Save YOLO labels
        label_path = Path(f"data/labels/{split}/image_{collected:04d}.txt")
        with open(label_path, 'w') as f:
            for obj in valid_objs:
                yolo_bbox = convert_to_yolo(obj['bbox'], w, h)
                f.write(f"{obj['id']} {' '.join([f'{x:.6f}' for x in yolo_bbox])}\n")
                
                # Save cropped object for classification
                if class_counts[obj['name']] < 100: # Limit classification images for balance
                    try:
                        x, y, bw, bh = obj['bbox']
                        # Add a small margin
                        margin = 0.05
                        x = max(0, x - margin * bw)
                        y = max(0, y - margin * bh)
                        bw = min(w - x, bw * (1 + 2 * margin))
                        bh = min(h - y, bh * (1 + 2 * margin))
                        
                        crop = img.crop((x, y, x + bw, y + bh))
                        crop = crop.resize((224, 224), Image.LANCZOS)
                        crop_name = f"{obj['name']}_{collected}_{i}.jpg"
                        crop.save(f"data/classification/{split}/{obj['name']}/{crop_name}")
                        class_counts[obj['name']] += 1
                    except Exception:
                        pass
        
        collected += 1
        if collected % 100 == 0:
            print(f"✅ Processed {collected}/{total_target} images...")

    print("\n✨ Data Preparation Complete!")
    print(f"Total Images: {collected}")
    print("Class distribution for classification crops:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")

if __name__ == "__main__":
    prepare_data()