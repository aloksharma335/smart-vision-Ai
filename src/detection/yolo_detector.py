"""
YOLOv8 Object Detection Module
Handles training, inference, and evaluation for object detection
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# 25 Selected classes
YOLO_CLASSES = [
    # Vehicles (6)
    'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'airplane',
    # Person (1)
    'person',
    # Outdoor (3)
    'traffic light', 'stop sign', 'bench',
    # Animals (6)
    'dog', 'cat', 'horse', 'bird', 'cow', 'elephant',
    # Food & Kitchen (5)
    'bottle', 'cup', 'bowl', 'pizza', 'cake',
    # Furniture (4)
    'chair', 'couch', 'bed', 'potted plant'
]


class YOLODetector:
    """YOLOv8 Object Detector"""
    
    def __init__(self, model_size: str = 'medium', device: str = 'cuda'):
        """
        Initialize YOLO Detector
        
        Args:
            model_size: Model size (nano, small, medium, large, xlarge)
            device: Device to use (cuda or cpu)
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        self.model_name = f'yolov8{model_size[0]}.pt'
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained YOLOv8 model"""
        try:
            from ultralytics import YOLO
            
            # Load model
            self.model = YOLO(self.model_name)
            
            # Set device
            self.model.to(self.device)
            
            logger.info(f"Loaded YOLOv8{self.model_size[0]} on {self.device}")
        
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            self.model = None
    
    def prepare_dataset(self, data_root: str, num_classes: int = 25):
        """
        Prepare dataset for YOLO training
        
        Args:
            data_root: Root directory of dataset
            num_classes: Number of classes
        """
        logger.info("Preparing dataset for YOLO training...")
        
        # Create data.yaml for YOLO
        data_config = {
            'path': str(Path(data_root).absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': num_classes,
            'names': YOLO_CLASSES
        }
        
        # Save data.yaml
        config_path = Path(data_root) / 'data.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(data_config, f)
        
        logger.info(f"Dataset configuration saved to {config_path}")
        return config_path
    
    def train(self, data_config: str, epochs: int = 50, batch_size: int = 16, 
              imgsz: int = 640, patience: int = 20, **kwargs):
        """
        Train YOLO model on custom dataset
        
        Args:
            data_config: Path to data.yaml
            epochs: Number of training epochs
            batch_size: Batch size
            imgsz: Image size
            patience: Early stopping patience
            **kwargs: Additional training arguments
        """
        if self.model is None:
            logger.error("Model not loaded. Cannot train.")
            return None
        
        logger.info(f"Starting YOLOv8 training for {epochs} epochs...")
        
        try:
            results = self.model.train(
                data=data_config,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                patience=patience,
                device=self.device,
                project='./models/yolo_training',
                name='smartvision_yolo',
                exist_ok=True,
                **kwargs
            )
            
            logger.info("Training completed successfully")
            return results
        
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return None
    
    def predict(self, source: str, conf: float = 0.5, iou: float = 0.45,
                max_det: int = 100) -> List[Dict]:
        """
        Run inference on image(s)
        
        Args:
            source: Image path or directory
            conf: Confidence threshold
            iou: IoU threshold for NMS
            max_det: Maximum detections per image
            
        Returns:
            List of detection results
        """
        if self.model is None:
            logger.error("Model not loaded. Cannot predict.")
            return []
        
        try:
            results = self.model.predict(
                source=source,
                conf=conf,
                iou=iou,
                max_det=max_det,
                device=self.device
            )
            
            logger.info(f"Inference completed on {source}")
            return results
        
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return []
    
    def evaluate(self, data_config: str) -> Dict:
        """
        Evaluate model on validation set
        
        Args:
            data_config: Path to data.yaml
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            logger.error("Model not loaded. Cannot evaluate.")
            return {}
        
        logger.info("Evaluating model...")
        
        try:
            metrics = self.model.val(data=data_config, device=self.device)
            
            logger.info(f"Evaluation completed. mAP@0.5: {metrics.box.map50:.3f}")
            return metrics
        
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return {}
    
    def save_model(self, save_path: str):
        """
        Save trained model
        
        Args:
            save_path: Path to save model
        """
        if self.model is None:
            logger.error("Model not loaded. Cannot save.")
            return
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def get_config(self) -> Dict:
        """Get YOLO configuration"""
        return {
            "model": "YOLOv8",
            "size": self.model_size,
            "device": self.device,
            "expected_map_50": "85-90%",
            "expected_map_50_95": "75-85%",
            "expected_fps": "30-50",
            "classes": len(YOLO_CLASSES)
        }


class YOLOTrainer:
    """YOLO Training Pipeline"""
    
    def __init__(self, data_root: str = "./data", model_size: str = 'medium'):
        """
        Initialize YOLO Trainer
        
        Args:
            data_root: Root directory of dataset
            model_size: Model size
        """
        self.data_root = Path(data_root)
        self.detector = YOLODetector(model_size=model_size)
        self.results = None
    
    def prepare_and_train(self, epochs: int = 50, batch_size: int = 16):
        """
        Complete training pipeline
        
        Args:
            epochs: Number of epochs
            batch_size: Batch size
            
        Returns:
            Training results
        """
        logger.info("Starting YOLO training pipeline...")
        
        # Prepare dataset
        data_config = self.detector.prepare_dataset(str(self.data_root))
        
        # Train
        self.results = self.detector.train(
            data_config=str(data_config),
            epochs=epochs,
            batch_size=batch_size
        )
        
        return self.results
    
    def evaluate_and_save(self, save_path: str):
        """
        Evaluate and save best model
        
        Args:
            save_path: Path to save model
        """
        # Evaluate
        metrics = self.detector.evaluate(str(self.data_root / "data.yaml"))
        
        # Save
        self.detector.save_model(save_path)
        
        return metrics


def create_yolo_data_yaml(data_root: str, num_classes: int = 25):
    """
    Create data.yaml for YOLO training
    
    Args:
        data_root: Root directory of dataset
        num_classes: Number of classes
        
    Returns:
        Path to created data.yaml
    """
    data_config = {
        'path': str(Path(data_root).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': num_classes,
        'names': YOLO_CLASSES
    }
    
    config_path = Path(data_root) / 'data.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(data_config, f)
    
    logger.info(f"Created data.yaml at {config_path}")
    return config_path


if __name__ == "__main__":
    # Initialize detector
    detector = YOLODetector(model_size='medium')
    print("YOLO Configuration:", detector.get_config())
