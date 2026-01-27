"""
Shared Labels Utility
Defines the 25 classes and metadata for both classification and detection.
"""

# The 25 selected classes from COCO
SMART_VISION_CLASSES = [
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

# Emoji mapping for labels
LABEL_EMOJIS = {
    'car': '🚗', 'truck': '🚚', 'bus': '🚌', 'motorcycle': '🏍️', 'bicycle': '🚲', 'airplane': '✈️',
    'person': '👤',
    'traffic light': '🚦', 'stop sign': '🛑', 'bench': '🪑',
    'dog': '🐕', 'cat': '🐱', 'horse': '🐴', 'bird': '🐦', 'cow': '🐄', 'elephant': '🐘',
    'bottle': '🍼', 'cup': '☕', 'bowl': '🥣', 'pizza': '🍕', 'cake': '🍰',
    'chair': '🪑', 'couch': '🛋️', 'bed': '🛏️', 'potted plant': '🪴'
}

# Industry vertical mapping
VERTICALS = {
    'Vehicles': ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'airplane'],
    'Public Safety': ['person', 'traffic light', 'stop sign'],
    'Animals': ['dog', 'cat', 'horse', 'bird', 'cow', 'elephant'],
    'Retail/Food': ['bottle', 'cup', 'bowl', 'pizza', 'cake'],
    'Indoor/Smart Home': ['chair', 'couch', 'bed', 'potted plant', 'bench']
}

def get_label_emoji(label: str) -> str:
    """Get emoji for a given label"""
    return LABEL_EMOJIS.get(label.lower(), '📦')

def get_class_name(class_id: int) -> str:
    """Get class name from ID (0-24)"""
    if 0 <= class_id < len(SMART_VISION_CLASSES):
        return SMART_VISION_CLASSES[class_id]
    return f"Unknown ({class_id})"

def get_class_id(class_name: str) -> int:
    """Get class ID from name"""
    try:
        return SMART_VISION_CLASSES.index(class_name.lower())
    except ValueError:
        return -1
