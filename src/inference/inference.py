"""
Inference Module for Classification
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
from PIL import Image
import logging

logger = logging.getLogger(__name__)

class Predictor:
    """Model prediction class"""
    
    def __init__(self, model, confidence_threshold=0.5):
        """
        Initialize predictor
        
        Args:
            model: Classification model instance
            confidence_threshold: Confidence threshold for predictions
        """
        self.model = model
        self.confidence_threshold = confidence_threshold
    
    def predict_single(self, image_path: str) -> Dict:
        """
        Predict on single image
        
        Args:
            image_path: Path to image
            
        Returns:
            Dict with prediction results
        """
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.model.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.model.device)
        
        self.model.model.eval()
        with torch.no_grad():
            outputs = self.model.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        return {
            'image_path': str(image_path),
            'predicted_class': predicted_class.item(),
            'confidence': confidence.item(),
            'probabilities': probabilities[0].cpu().numpy().tolist()
        }
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        Predict on multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting {image_path}: {e}")
        
        return results
    
    def predict_with_yolo(self, image_path: str, yolo_model) -> Dict:
        """
        Predict with YOLO detection + Classification
        
        Args:
            image_path: Path to image
            yolo_model: YOLO detection model
            
        Returns:
            Dict with detection and classification results
        """
        # YOLO detection
        detections = yolo_model.predict(image_path, conf=0.3)
        
        # Classification on detected objects
        image = Image.open(image_path)
        results = {
            'image_path': str(image_path),
            'detections': []
        }
        
        for det in detections[0].boxes.data:
            x1, y1, x2, y2, conf, cls = det
            
            # Crop detected region
            crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
            crop_array = np.array(crop)
            
            # Classify cropped region
            classification_result = self.predict_single(str(crop))
            
            results['detections'].append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'detection_confidence': float(conf),
                'detection_class': int(cls),
                'classification': classification_result
            })
        
        return results