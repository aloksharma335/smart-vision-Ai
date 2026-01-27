"""
Inference Pipeline Module
Combines classification and detection into a unified interface
"""

import torch
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import time
from typing import Dict, List, Tuple

from src.classification.models import ModelFactory
from src.utils.labels import SMART_VISION_CLASSES

class InferencePipeline:
    """Unified pipeline for SmartVision AI inference"""
    
    def __init__(self, device: str = None):
        """Initialize pipeline with available hardware"""
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = None
        self.classifiers = {}
        
    def load_detector(self, model_path: str = "yolov8n.pt"):
        """Load YOLO detector"""
        self.detector = YOLO(model_path)
        self.detector.to(self.device)
        return self.detector
        
    def load_classifier(self, model_name: str, weights_path: str = None):
        """Load a specific classification model"""
        model_obj = ModelFactory.create_model(model_name)
        if weights_path and Path(weights_path).exists():
            model_obj.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        
        model_obj.model.eval()
        model_obj.model.to(self.device)
        self.classifiers[model_name] = model_obj
        return model_obj

    def detect(self, image: Image.Image, conf: float = 0.5) -> Dict:
        """Run object detection"""
        if self.detector is None:
            self.load_detector()
            
        start_time = time.time()
        results = self.detector.predict(image, conf=conf, verbose=False)
        inference_time = (time.time() - start_time) * 1000
        
        return {
            "results": results[0],
            "time": inference_time,
            "count": len(results[0].boxes)
        }

    def classify(self, image: Image.Image, model_name: str) -> Dict:
        """Run image classification"""
        if model_name not in self.classifiers:
            self.load_classifier(model_name)
            
        model_obj = self.classifiers[model_name]
        transform = model_obj.transform
        
        img_tensor = transform(image).unsqueeze(0).to(self.device)
        
        start_time = time.time()
        with torch.no_grad():
            output = model_obj.model(img_tensor)
            
        inference_time = (time.time() - start_time) * 1000
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_prob, top_class = torch.topk(probabilities, 5)
        
        return {
            "class_ids": top_class.cpu().numpy(),
            "probabilities": top_prob.cpu().numpy(),
            "time": inference_time,
            "classes": [SMART_VISION_CLASSES[i] if i < len(SMART_VISION_CLASSES) else f"Class {i}" for i in top_class]
        }