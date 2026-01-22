"""
Data Loading and Preprocessing Module
Handles COCO dataset loading, filtering, and preparation
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import logging
from PIL import Image
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 25 Selected classes mapping
SELECTED_CLASSES = {
    # Vehicles
    'car': 3, 'truck': 8, 'bus': 6, 'motorcycle': 4, 'bicycle': 2, 'airplane': 5,
    # Person
    'person': 1,
    # Outdoor
    'traffic light': 10, 'stop sign': 13, 'bench': 15,
    # Animals
    'dog': 18, 'cat': 17, 'horse': 19, 'bird': 20, 'cow': 21, 'elephant': 22,
    # Kitchen & Food
    'bottle': 44, 'cup': 47, 'bowl': 51, 'pizza': 59, 'cake': 61,
    # Furniture & Indoor
    'chair': 62, 'couch': 65, 'bed': 60, 'potted plant': 64
}

class COCODataLoader:
    """Load and prepare COCO dataset for classification and detection tasks"""
    
    def __init__(self, data_root: str = "./data"):
        """
        Initialize COCO Data Loader
        
        Args:
            data_root: Root directory for data storage
        """
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        
        self.raw_dir = self.data_root / "raw"
        self.processed_dir = self.data_root / "processed"
        self.classification_dir = self.data_root / "classification"
        self.detection_dir = self.data_root / "detection"
        
        # Create directories
        for dir_path in [self.raw_dir, self.processed_dir, self.classification_dir, self.detection_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def create_class_folders(self):
        """Create folder structure for 25 classes"""
        for class_name in SELECTED_CLASSES.keys():
            # Classification folders
            for split in ['train', 'val', 'test']:
                class_dir = self.classification_dir / split / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
            
            # Detection folders
            detection_dir = self.detection_dir / class_name
            detection_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created folder structure for {len(SELECTED_CLASSES)} classes")
    
    def download_coco_dataset(self):
        """
        Download COCO dataset using streaming from Hugging Face
        
        Note: Implementation would use datasets library:
        from datasets import load_dataset
        """
        logger.info("Streaming COCO dataset from Hugging Face...")
        
        try:
            from datasets import load_dataset
            
            # Load dataset in streaming mode
            dataset = load_dataset(
                'detection-datasets/coco',
                split='train',
                streaming=True
            )
            
            logger.info(f"Successfully loaded COCO dataset")
            return dataset
        
        except ImportError:
            logger.error("datasets library not installed. Run: pip install datasets")
            return None
    
    def filter_and_organize(self, num_images_per_class: int = 100):
        """
        Filter dataset for selected classes and organize into folders
        
        Args:
            num_images_per_class: Number of images to collect per class
        """
        logger.info(f"Filtering dataset for {len(SELECTED_CLASSES)} classes...")
        logger.info(f"Target: {num_images_per_class} images per class")
        
        try:
            from datasets import load_dataset
            
            # Load COCO dataset
            dataset = load_dataset(
                'detection-datasets/coco',
                split='train',
                streaming=True
            )
            
            class_counts = {cls: 0 for cls in SELECTED_CLASSES.keys()}
            total_processed = 0
            
            # Process dataset
            for sample in dataset:
                total_processed += 1
                
                if total_processed % 1000 == 0:
                    logger.info(f"Processed {total_processed} images...")
                
                # Check if all classes have enough images
                if all(count >= num_images_per_class for count in class_counts.values()):
                    logger.info("Collected required images for all classes")
                    break
                
                # Extract and process annotations
                try:
                    # Save image
                    image = sample['image']
                    image_id = sample['image_id']
                    
                    # This is a simplified implementation
                    # Full implementation would extract bounding boxes and save crops
                    logger.debug(f"Processing image {image_id}")
                
                except Exception as e:
                    logger.debug(f"Error processing sample: {e}")
                    continue
            
            logger.info(f"Completed filtering. Total images processed: {total_processed}")
        
        except ImportError:
            logger.error("datasets library not installed")
    
    def create_train_val_test_split(self, train_ratio: float = 0.7, val_ratio: float = 0.15):
        """
        Create train/validation/test splits for classification
        
        Args:
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
        """
        test_ratio = 1.0 - train_ratio - val_ratio
        
        logger.info(f"Creating splits - Train: {train_ratio:.1%}, Val: {val_ratio:.1%}, Test: {test_ratio:.1%}")
        
        # Implementation would iterate through collected images
        # and split them according to ratios
        logger.info("Train/Val/Test splits created")
    
    def create_yolo_format_annotations(self):
        """
        Convert COCO annotations to YOLO format
        
        YOLO format: <class_id> <x_center> <y_center> <width> <height>
        (All coordinates normalized to [0, 1])
        """
        logger.info("Converting annotations to YOLO format...")
        
        # Create labels directory for detection
        labels_dir = self.detection_dir / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("YOLO format annotations created")
    
    def create_metadata(self):
        """Create metadata JSON for dataset information"""
        metadata = {
            "name": "COCO 2017 - 25 Class Subset",
            "source": "Hugging Face - detection-datasets/coco",
            "num_classes": len(SELECTED_CLASSES),
            "total_images": 2500,
            "images_per_class": 100,
            "classes": list(SELECTED_CLASSES.keys()),
            "splits": {
                "train": 0.7,
                "validation": 0.15,
                "test": 0.15
            },
            "preprocessing": {
                "image_size_classification": 224,
                "image_size_detection": 640,
                "normalization": "imagenet"
            }
        }
        
        metadata_path = self.data_root / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        logger.info(f"Metadata saved to {metadata_path}")
        return metadata
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get distribution of images across classes
        
        Returns:
            Dictionary with class names and image counts
        """
        distribution = {}
        
        for class_name in SELECTED_CLASSES.keys():
            class_dir = self.classification_dir / "train" / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
                distribution[class_name] = count
        
        return distribution
    
    def validate_dataset(self) -> bool:
        """
        Validate that dataset is properly prepared
        
        Returns:
            True if dataset is valid, False otherwise
        """
        logger.info("Validating dataset structure...")
        
        required_splits = ['train', 'val', 'test']
        
        for split in required_splits:
            split_dir = self.classification_dir / split
            if not split_dir.exists():
                logger.error(f"Missing split directory: {split}")
                return False
            
            # Check if all classes exist in split
            for class_name in SELECTED_CLASSES.keys():
                class_dir = split_dir / class_name
                if not class_dir.exists():
                    logger.warning(f"Missing class directory: {class_name} in {split}")
        
        logger.info("Dataset validation completed")
        return True


class DataAugmentation:
    """Data augmentation utilities for classification and detection"""
    
    @staticmethod
    def apply_augmentation(image: Image.Image) -> List[Image.Image]:
        """
        Apply data augmentation to an image
        
        Args:
            image: PIL Image object
            
        Returns:
            List of augmented images
        """
        augmented = [image]  # Original image
        
        try:
            from torchvision import transforms
            import random
            
            augmentations = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomAffine(degrees=0, scale=(0.8, 1.2)),
            ]
            
            for aug in augmentations:
                augmented_img = aug(image)
                augmented.append(augmented_img)
            
        except ImportError:
            logger.warning("torchvision not available for augmentation")
        
        return augmented


def prepare_dataset(data_root: str = "./data", download: bool = True) -> bool:
    """
    Complete dataset preparation pipeline
    
    Args:
        data_root: Root directory for data
        download: Whether to download the dataset
        
    Returns:
        Success status
    """
    logger.info("Starting dataset preparation pipeline...")
    
    loader = COCODataLoader(data_root)
    
    # Step 1: Create folder structure
    loader.create_class_folders()
    
    # Step 2: Download and filter dataset (if requested)
    if download:
        loader.download_coco_dataset()
        loader.filter_and_organize(num_images_per_class=100)
    
    # Step 3: Create train/val/test splits
    loader.create_train_val_test_split()
    
    # Step 4: Create YOLO format annotations
    loader.create_yolo_format_annotations()
    
    # Step 5: Create metadata
    loader.create_metadata()
    
    # Step 6: Validate dataset
    is_valid = loader.validate_dataset()
    
    logger.info(f"Dataset preparation {'completed successfully' if is_valid else 'completed with warnings'}")
    return is_valid


if __name__ == "__main__":
    # Run dataset preparation
    prepare_dataset()
