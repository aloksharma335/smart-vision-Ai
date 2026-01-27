"""
imagenet_classes.py
Provides get_imagenet_class_name(class_id) -> human readable name.
Uses torchvision weights metadata when available; falls back to generic names.
"""

import streamlit as st
from typing import List

try:
    from torchvision.models import ResNet50_Weights
    IMAGENET_CATEGORIES: List[str] = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
except Exception:
    # Fallback: generic names to avoid KeyError; keeps length 1000
    IMAGENET_CATEGORIES = [f"class_{i}" for i in range(1000)]

def get_imagenet_class_name(class_id: int) -> str:
    """
    Return the ImageNet class name for a given class_id (0-999).
    """
    idx = int(class_id)
    if 0 <= idx < len(IMAGENET_CATEGORIES):
        return IMAGENET_CATEGORIES[idx].title()
    return f"Unknown Class {idx}"
