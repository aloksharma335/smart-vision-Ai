"""
Master Training Script for SmartVision AI
Trains all 4 classification models and fine-tunes YOLOv8.
"""

import os
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import logging

from prepare_data import prepare_data
from src.classification.models import ModelFactory
from src.training.train import Trainer, ImageDataset
from src.utils.labels import SMART_VISION_CLASSES
from ultralytics import YOLO

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_classification_models(epochs=10, batch_size=32):
    """Train all 4 classification architectures"""
    models_to_train = ['resnet50', 'vgg16', 'mobilenetv2', 'efficientnetb0']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Path setup
    data_root = Path("data/classification")
    model_save_dir = Path("models")
    model_save_dir.mkdir(exist_ok=True)
    
    for model_name in models_to_train:
        logger.info(f"🚀 Starting training for {model_name}...")
        
        # Build model
        model_wrapper = ModelFactory.create_model(model_name)
        
        # Prepare datasets
        train_paths, train_labels = [], []
        val_paths, val_labels = [], []
        
        for cls_idx, cls_name in enumerate(SMART_VISION_CLASSES):
            # Train images
            cls_train_dir = data_root / "train" / cls_name
            if cls_train_dir.exists():
                for img_path in cls_train_dir.glob("*.jpg"):
                    train_paths.append(img_path)
                    train_labels.append(cls_idx)
            
            # Val images
            cls_val_dir = data_root / "val" / cls_name
            if cls_val_dir.exists():
                for img_path in cls_val_dir.glob("*.jpg"):
                    val_paths.append(img_path)
                    val_labels.append(cls_idx)
        
        if not train_paths:
            logger.error(f"No training data found for {model_name}. Skipping.")
            continue
            
        train_ds = ImageDataset(train_paths, train_labels, transform=model_wrapper.transform)
        val_ds = ImageDataset(val_paths, val_labels, transform=model_wrapper.transform)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        
        # Train
        trainer = Trainer(model_wrapper, device=device, num_epochs=epochs)
        trainer.train(train_loader, val_loader)
        
        # Save
        save_path = model_save_dir / f"{model_name}_best.pt"
        torch.save(model_wrapper.model.state_dict(), save_path)
        logger.info(f"✅ Finished training {model_name}. Saved to {save_path}")

def train_yolo_model(epochs=30):
    """Fine-tune YOLOv8 on COCO subset"""
    logger.info("🚀 Starting YOLOv8 fine-tuning...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_config = Path("data/data.yaml")
    
    if not data_config.exists():
        # Create data.yaml if missing
        import yaml
        config = {
            'path': str(Path("data").absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': 25,
            'names': SMART_VISION_CLASSES
        }
        with open(data_config, 'w') as f:
            yaml.dump(config, f)
            
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_config),
        epochs=epochs,
        imgsz=640,
        device=device,
        project="runs/detect",
        name="smart_vision_yolo",
        exist_ok=True
    )
    
    # Save weights to central models directory
    best_weights = Path("runs/detect/smart_vision_yolo/weights/best.pt")
    if best_weights.exists():
        import shutil
        shutil.copy(best_weights, Path("models/yolov8_best.pt"))
        logger.info("✅ YOLO training complete. Weights saved to models/yolov8_best.pt")

if __name__ == "__main__":
    # 1. Prepare Data
    # Check if we have both images and classification data
    has_images = Path("data/images/train").exists() and any(Path("data/images/train").iterdir())
    has_class = Path("data/classification/train").exists() and any(Path("data/classification/train").iterdir())
    
    if not (has_images and has_class):
        logger.info("📦 Data incomplete or not found. Running prepare_data.py...")
        prepare_data()
    else:
        logger.info("✅ Full data directory found. Skipping preparation.")
        
    # 2. Train Classification
    # We use small number of epochs for quick verification, user can increase it
    train_classification_models(epochs=1, batch_size=16) 
    
    # 3. Train Detection
    train_yolo_model(epochs=1)
    
    logger.info("\n" + "="*50)
    logger.info("🎉 ALL TRAINING TASKS COMPLETED SUCCESSFULLY!")
    logger.info("="*50)
