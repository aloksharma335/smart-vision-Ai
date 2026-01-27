"""
Classification Models Module
Implements VGG16, ResNet50, MobileNetV2, and EfficientNetB0
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
import logging
from pathlib import Path
from typing import Tuple, Dict
import numpy as np

logger = logging.getLogger(__name__)

# Number of classes
NUM_CLASSES = 25

class ClassificationModel:
    """Base class for classification models"""
    
    def __init__(self, model_name: str, num_classes: int = NUM_CLASSES, device: str = 'cuda'):
        """
        Initialize classification model
        
        Args:
            model_name: Name of the model (vgg16, resnet50, mobilenetv2, efficientnet)
            num_classes: Number of output classes
            device: Device to use (cuda or cpu)
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.transform = self._get_transforms()
    
    def _get_transforms(self) -> transforms.Compose:
        """Get image transforms for preprocessing"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _add_classification_head(self, base_model, in_features: int) -> nn.Sequential:
        """
        Add custom classification head to base model
        
        Args:
            base_model: Pre-trained base model
            in_features: Number of input features
            
        Returns:
            Modified model with new classification head
        """
        classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.num_classes)
        )
        return classifier

    def _safe_load_model(self, model_func, weights_enum):
        """Safely load model and handle corrupted weight downloads"""
        try:
            return model_func(weights=weights_enum.DEFAULT)
        except RuntimeError as e:
            if "invalid hash value" in str(e):
                logger.error(f"Corrupted weights detected for {self.model_name}.")
                logger.error("Try running: python clear_torch_cache.py")
                # Fallback to loading without weights if possible, or re-raise
                raise RuntimeError(
                    f"Corrupted cache for {self.model_name}. "
                    "Please run 'python clear_torch_cache.py' to fix this."
                ) from e
            raise e


class VGG16Model(ClassificationModel):
    """VGG16 Transfer Learning Model"""
    
    def __init__(self, num_classes: int = NUM_CLASSES, freeze_base: bool = True):
        """
        Initialize VGG16
        
        Args:
            num_classes: Number of classes
            freeze_base: Whether to freeze convolutional base
        """
        super().__init__("vgg16", num_classes)
        self.freeze_base = freeze_base
        self._build_model()
    
    def _build_model(self):
        """Build VGG16 model with custom head"""
        # Load pre-trained VGG16
        self.model = self._safe_load_model(models.vgg16, models.VGG16_Weights)
        
        # Freeze base layers if specified
        if self.freeze_base:
            for param in self.model.features.parameters():
                param.requires_grad = False
        
        # Get number of input features for classifier
        in_features = self.model.classifier[0].in_features
        
        # Replace classifier
        self.model.classifier = self._add_classification_head(self.model, in_features)
        
        # Move to device
        self.model = self.model.to(self.device)
        
        logger.info(f"VGG16 model built. Base layers frozen: {self.freeze_base}")
    
    def get_config(self) -> Dict:
        """Get model configuration"""
        return {
            "architecture": "VGG16",
            "pretrained": True,
            "freeze_base": self.freeze_base,
            "expected_accuracy": "80-85%",
            "inference_time_ms": 150,
            "model_size_mb": 550
        }


class ResNet50Model(ClassificationModel):
    """ResNet50 Transfer Learning Model"""
    
    def __init__(self, num_classes: int = NUM_CLASSES, fine_tune_layers: int = 20):
        """
        Initialize ResNet50
        
        Args:
            num_classes: Number of classes
            fine_tune_layers: Number of layers to unfreeze for fine-tuning
        """
        super().__init__("resnet50", num_classes)
        self.fine_tune_layers = fine_tune_layers
        self._build_model()
    
    def _build_model(self):
        """Build ResNet50 model with fine-tuning"""
        # Load pre-trained ResNet50
        self.model = self._safe_load_model(models.resnet50, models.ResNet50_Weights)
        
        # Freeze earlier layers, unfreeze last N layers for fine-tuning
        params_list = list(self.model.parameters())
        freeze_count = len(params_list) - self.fine_tune_layers
        
        for i, param in enumerate(params_list):
            if i < freeze_count:
                param.requires_grad = False
        
        # Replace final layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, self.num_classes)
        
        # Move to device
        self.model = self.model.to(self.device)
        
        logger.info(f"ResNet50 model built. Fine-tuning {self.fine_tune_layers} layers")
    
    def get_config(self) -> Dict:
        """Get model configuration"""
        return {
            "architecture": "ResNet50",
            "pretrained": True,
            "fine_tune_layers": self.fine_tune_layers,
            "expected_accuracy": "85-90%",
            "inference_time_ms": 100,
            "model_size_mb": 100
        }


class MobileNetV2Model(ClassificationModel):
    """MobileNetV2 Transfer Learning Model (optimized for mobile)"""
    
    def __init__(self, num_classes: int = NUM_CLASSES, freeze_base: bool = True):
        """
        Initialize MobileNetV2
        
        Args:
            num_classes: Number of classes
            freeze_base: Whether to freeze base layers
        """
        super().__init__("mobilenetv2", num_classes)
        self.freeze_base = freeze_base
        self._build_model()
    
    def _build_model(self):
        """Build MobileNetV2 model"""
        # Load pre-trained MobileNetV2
        self.model = self._safe_load_model(models.mobilenet_v2, models.MobileNet_V2_Weights)
        
        # Freeze base layers
        if self.freeze_base:
            for param in self.model.features.parameters():
                param.requires_grad = False
        
        # Replace classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, self.num_classes)
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        logger.info("MobileNetV2 model built (optimized for mobile/edge)")
    
    def get_config(self) -> Dict:
        """Get model configuration"""
        return {
            "architecture": "MobileNetV2",
            "pretrained": True,
            "freeze_base": self.freeze_base,
            "expected_accuracy": "82-87%",
            "inference_time_ms": 50,
            "model_size_mb": 40,
            "optimized_for": "mobile/edge"
        }


class EfficientNetB0Model(ClassificationModel):
    """EfficientNetB0 Transfer Learning Model"""
    
    def __init__(self, num_classes: int = NUM_CLASSES, fine_tune: bool = True, 
                 mixed_precision: bool = True):
        """
        Initialize EfficientNetB0
        
        Args:
            num_classes: Number of classes
            fine_tune: Whether to fine-tune upper layers
            mixed_precision: Whether to use mixed precision training
        """
        super().__init__("efficientnetb0", num_classes)
        self.fine_tune = fine_tune
        self.mixed_precision = mixed_precision
        self._build_model()
    
    def _build_model(self):
        """Build EfficientNetB0 model"""
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            
            # Load pre-trained EfficientNetB0
            self.model = self._safe_load_model(efficientnet_b0, EfficientNet_B0_Weights)
            
            # Fine-tune upper layers
            if not self.fine_tune:
                for param in self.model.features.parameters():
                    param.requires_grad = False
            
            # Replace classifier
            in_features = self.model.classifier[1].in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(in_features, self.num_classes)
            )
            
            # Move to device
            self.model = self.model.to(self.device)
            
            logger.info(f"EfficientNetB0 model built. Mixed precision: {self.mixed_precision}")
        
        except ImportError:
            logger.error("EfficientNetB0 requires torchvision >= 0.11")
            self.model = None


class ModelFactory:
    """Factory for creating classification models"""
    
    MODELS = {
        'vgg16': VGG16Model,
        'resnet50': ResNet50Model,
        'mobilenetv2': MobileNetV2Model,
        'efficientnetb0': EfficientNetB0Model
    }
    
    @classmethod
    def create_model(cls, model_name: str, **kwargs) -> ClassificationModel:
        """
        Create a classification model
        
        Args:
            model_name: Name of the model
            **kwargs: Additional arguments for model initialization
            
        Returns:
            Initialized model
            
        Raises:
            ValueError: If model name is not recognized
        """
        if model_name not in cls.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(cls.MODELS.keys())}")
        
        return cls.MODELS[model_name](**kwargs)
    
    @classmethod
    def get_all_models(cls) -> Dict:
        """Get all available models"""
        return cls.MODELS


def load_model(model_path: str, device: str = 'cuda') -> nn.Module:
    """
    Load a trained model from checkpoint
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    logger.info(f"Loaded model from {model_path}")
    return checkpoint


def save_model(model: nn.Module, save_path: str):
    """
    Save model checkpoint
    
    Args:
        model: Model to save
        save_path: Path to save model
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(model.state_dict(), save_path)
    logger.info(f"Model saved to {save_path}")


if __name__ == "__main__":
    # Test model creation
    models_to_test = ['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0']
    
    for model_name in models_to_test:
        try:
            model = ModelFactory.create_model(model_name)
            config = model.get_config()
            print(f"\n{model_name.upper()}: {config}")
        except Exception as e:
            print(f"Error creating {model_name}: {e}")
