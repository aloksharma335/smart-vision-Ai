from datasets import load_dataset
import json
from pathlib import Path
import os

def prepare_yolo_data():
    """Download and prepare COCO dataset for YOLO"""
    print("Downloading COCO dataset...")
    ds = load_dataset("detection-datasets/coco", split="train", streaming=True)
    
    categories = ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'airplane', 'person',
                  'traffic light', 'stop sign', 'bench', 'dog', 'cat', 'horse', 'bird',
                  'cow', 'elephant', 'bottle', 'cup', 'bowl', 'pizza', 'cake', 'chair',
                  'couch', 'bed', 'potted plant']
    
    splits = {'train': 0.7, 'val': 0.15, 'test': 0.15}
    count = {split: 0 for split in splits}
    
    for idx, sample in enumerate(ds):
        if idx >= 2500:  # 2500 images total
            break
        
        # Determine split
        if idx < int(2500 * 0.7):
            split = 'train'
        elif idx < int(2500 * 0.85):
            split = 'val'
        else:
            split = 'test'
        
        image = sample['image']
        image.save(f"data/images/{split}/image_{idx}.jpg")
        
        # Create YOLO format labels
        h, w = image.size
        labels_txt = f"data/labels/{split}/image_{idx}.txt"
        with open(labels_txt, 'w') as f:
            for obj in sample.get('objects', {}).get('bbox', []):
                # Convert to YOLO format (normalized)
                pass
        
        count[split] += 1
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1} images...")
    
    print(f"Data prepared: train={count['train']}, val={count['val']}, test={count['test']}")

if __name__ == "__main__":
    prepare_yolo_data()