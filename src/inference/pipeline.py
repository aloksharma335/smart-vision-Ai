"""
Inference Pipeline Module
End-to-end prediction pipeline: YOLO detection + optional CNN classification
"""

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import logging

logger = logging.getLogger(__name__)

class InferencePipeline:
    """End-to-end inference pipeline"""
    
    def __init__(self, yolo_model_path: str, classification_models: Dict = None, device: str = 'cuda'):
        """
        Initialize inference pipeline
        
        Args:
            yolo_model_path: Path to trained YOLOv8 model
            classification_models: Dict of trained CNN models {name: path}
            device: Device (cuda or cpu)
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.yolo_model_path = yolo_model_path
        self.classification_models = classification_models or {}
        
        self.yolo_model = None
        self.cnn_models = {}
        
        # Load YOLO
        self._load_yolo()
        
        # Load CNNs if provided
        if self.classification_models:
            self._load_cnns()
    
    def _load_yolo(self):
        """Load YOLOv8 model"""
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(self.yolo_model_path)
            self.yolo_model.to(self.device)
            logger.info(f"YOLOv8 model loaded from {self.yolo_model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
    
    def _load_cnns(self):
        """Load CNN classification models"""
        try:
            from src.classification.models import ModelFactory
            
            for model_name, model_path in self.classification_models.items():
                model = ModelFactory.create_model(model_name.split('_')[0])
                state_dict = torch.load(model_path, map_location=self.device)
                model.model.load_state_dict(state_dict)
                model.model = model.model.to(self.device)
                model.model.eval()
                self.cnn_models[model_name] = model
                logger.info(f"CNN model {model_name} loaded")
        except Exception as e:
            logger.error(f"Failed to load CNN models: {e}")
    
    def detect_objects(self, image_path: str, conf: float = 0.5) -> List[Dict]:
        """
        Detect objects using YOLO
        
        Args:
            image_path: Path to image
            conf: Confidence threshold
            
        Returns:
            List of detections with bboxes and labels
        """
        if not self.yolo_model:
            logger.error("YOLO model not loaded")
            return []
        
        try:
            results = self.yolo_model.predict(image_path, conf=conf, device=self.device)
            
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    det = {
                        'bbox': box.xyxy[0].cpu().numpy(),
                        'confidence': float(box.conf),
                        'class_id': int(box.cls),
                        'class_name': result.names[int(box.cls)]
                    }
                    detections.append(det)
            
            return detections
        
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def classify_crop(self, image: Image.Image, bbox: np.ndarray) -> Dict:
        """
        Classify a cropped region using CNN
        
        Args:
            image: PIL Image
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Classification results from all models
        """
        if not self.cnn_models:
            return {}
        
        try:
            # Crop image
            x1, y1, x2, y2 = bbox.astype(int)
            crop = image.crop((x1, y1, x2, y2))
            
            # Preprocess
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
            
            img_tensor = transform(crop).unsqueeze(0).to(self.device)
            
            # Get predictions from all models
            results = {}
            with torch.no_grad():
                for model_name, model in self.cnn_models.items():
                    output = model.model(img_tensor)
                    probabilities = torch.softmax(output, dim=1)
                    top_k = torch.topk(probabilities, k=3, dim=1)
                    
                    results[model_name] = {
                        'predictions': top_k.indices[0].cpu().numpy().tolist(),
                        'confidence': top_k.values[0].cpu().numpy().tolist()
                    }
            
            return results
        
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            return {}
    
    def process_image(self, image_path: str, detect_conf: float = 0.5,
                     use_classification: bool = False) -> Dict:
        """
        Full pipeline: detect + optional classify
        
        Args:
            image_path: Path to image
            detect_conf: Detection confidence threshold
            use_classification: Whether to run CNN classification on detections
            
        Returns:
            Dictionary with detections and optional classifications
        """
        # Load image
        image = Image.open(image_path)
        
        # Detect
        detections = self.detect_objects(image_path, conf=detect_conf)
        
        # Classify detections if requested
        if use_classification and self.cnn_models:
            for det in detections:
                det['classifications'] = self.classify_crop(image, det['bbox'])
        
        return {
            'image_path': image_path,
            'image_size': image.size,
            'detections': detections,
            'num_detections': len(detections)
        }
    
    def visualize(self, image_path: str, detections: List[Dict], output_path: str = None):
        """
        Visualize detections on image
        
        Args:
            image_path: Path to image
            detections: List of detections
            output_path: Optional output path to save annotated image
        """
        try:
            image = cv2.imread(str(image_path))
            
            for det in detections:
                x1, y1, x2, y2 = det['bbox'].astype(int)
                conf = det['confidence']
                class_name = det['class_name']
                
                # Draw bbox
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"{class_name} ({conf:.2f})"
                cv2.putText(image, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            if output_path:
                cv2.imwrite(str(output_path), image)
            
            return image
        
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            return None


if __name__ == "__main__":
    # Example usage
    pipeline = InferencePipeline(
        yolo_model_path="./models/yolo_v8_smartvision.pt",
        classification_models={
            'vgg16': './models/vgg16_best.pth',
            'resnet50': './models/resnet50_best.pth'
        }
    )
    
    # Process image
    result = pipeline.process_image(
        'test_image.jpg',
        detect_conf=0.5,
        use_classification=True
    )
    
    print(f"Detections: {result['num_detections']}")
