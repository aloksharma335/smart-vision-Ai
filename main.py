"""
Smart Vision AI - Main Entry Point with Pre-trained Models
No dataset download required!
"""

import logging
from pathlib import Path
import torch
import yaml
import argparse
import sys

from src.classification.models import ModelFactory
from src.inference.inference import Predictor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def predict_single(model_name: str, image_path: str, config: dict):
    """Predict on single image"""
    logger.info(f"Loading pre-trained {model_name}...")
    
    image_path = Path(image_path)
    if not image_path.exists():
        logger.error(f"❌ Image not found: {image_path}")
        return None
    
    try:
        # Create model
        model = ModelFactory.create_model(
            model_name,
            num_classes=config['models']['classification']['num_classes']
        )
        logger.info(f"✅ Loaded pre-trained {model_name}")
        
        # Create predictor
        predictor = Predictor(model)
        
        # Predict
        result = predictor.predict_single(str(image_path))
        
        # Display results
        logger.info("\n" + "="*70)
        logger.info("PREDICTION RESULT")
        logger.info("="*70)
        logger.info(f"Image: {image_path.name}")
        logger.info(f"Predicted Class: {result['predicted_class']}")
        logger.info(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        logger.info("="*70 + "\n")
        
        return result
    
    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)
        return None


def batch_predict(model_name: str, image_dir: str, config: dict):
    """Batch prediction on multiple images"""
    logger.info(f"Loading pre-trained {model_name}...")
    
    image_dir = Path(image_dir)
    if not image_dir.exists():
        logger.error(f"❌ Directory not found: {image_dir}")
        return
    
    # Get all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.PNG'}
    images = [f for f in image_dir.glob('*') if f.suffix in image_extensions]
    
    if not images:
        logger.error(f"❌ No images found in {image_dir}")
        return
    
    logger.info(f"✅ Found {len(images)} images\n")
    
    # Create model
    try:
        model = ModelFactory.create_model(
            model_name,
            num_classes=config['models']['classification']['num_classes']
        )
        predictor = Predictor(model)
        
        # Predict on all
        logger.info("Predicting on all images...")
        logger.info("="*70)
        
        results = []
        for idx, img_path in enumerate(images, 1):
            try:
                result = predictor.predict_single(str(img_path))
                result['filename'] = img_path.name
                results.append(result)
                
                logger.info(
                    f"[{idx:3d}/{len(images)}] {img_path.name:30s} → "
                    f"Class: {result['predicted_class']:3d} | "
                    f"Confidence: {result['confidence']*100:6.2f}%"
                )
            except Exception as e:
                logger.error(f"[{idx:3d}/{len(images)}] {img_path.name:30s} → Error: {e}")
        
        logger.info("="*70)
        logger.info(f"✅ Completed {len(results)}/{len(images)} predictions\n")
        
        return results
    
    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)


def compare_models(image_path: str, config: dict):
    """Compare all models on same image"""
    logger.info("Comparing all pre-trained models...\n")
    
    image_path = Path(image_path)
    if not image_path.exists():
        logger.error(f"❌ Image not found: {image_path}")
        return
    
    models_to_test = ['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0']
    
    logger.info(f"Testing image: {image_path.name}\n")
    logger.info("="*90)
    logger.info(f"{'Model':<20} | {'Predicted Class':<20} | {'Confidence':<15} | {'Speed':<10}")
    logger.info("="*90)
    
    import time
    
    for model_name in models_to_test:
        try:
            start = time.time()
            
            model = ModelFactory.create_model(
                model_name,
                num_classes=config['models']['classification']['num_classes']
            )
            predictor = Predictor(model)
            result = predictor.predict_single(str(image_path))
            
            inference_time = (time.time() - start) * 1000  # ms
            
            logger.info(
                f"{model_name:<20} | {result['predicted_class']:<20} | "
                f"{result['confidence']*100:>6.2f}%         | {inference_time:>6.0f}ms"
            )
        except Exception as e:
            logger.error(f"{model_name:<20} | Error: {str(e)[:40]:<20}")
    
    logger.info("="*90 + "\n")


def show_help():
    """Show usage examples"""
    help_text = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    Smart Vision AI - Usage Examples                        ║
╚════════════════════════════════════════════════════════════════════════════╝

📋 AVAILABLE MODES:

1️⃣  SINGLE IMAGE PREDICTION
   $ python main.py --mode predict --model resnet50 --image path/to/image.jpg
   
   Available models: vgg16, resnet50, mobilenetv2, efficientnetb0
   Example:
   $ python main.py --mode predict --model resnet50 --image test.jpg

2️⃣  BATCH PREDICTION (Multiple Images)
   $ python main.py --mode batch --model resnet50 --image-dir path/to/images/
   
   Example:
   $ python main.py --mode batch --model resnet50 --image-dir ./images/

3️⃣  COMPARE ALL MODELS
   $ python main.py --mode compare --image path/to/image.jpg
   
   Example:
   $ python main.py --mode compare --image test.jpg

4️⃣  SHOW MODEL INFO
   $ python main.py --mode info

5️⃣  HELP (This message)
   $ python main.py --help

════════════════════════════════════════════════════════════════════════════

💡 QUICK START:

   Step 1: Create test image directory
   $ mkdir -p images
   $ cp your_images.jpg images/

   Step 2: Run batch prediction
   $ python main.py --mode batch --model resnet50 --image-dir images/

   Step 3: Check results
   Results will be displayed in terminal

════════════════════════════════════════════════════════════════════════════

📦 REQUIREMENTS (Install if needed):
   $ pip install -r requirements-minimal.txt

════════════════════════════════════════════════════════════════════════════
    """
    print(help_text)


def show_model_info(config: dict):
    """Show available models info"""
    info_text = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    Available Pre-trained Models                            ║
╚════════════════════════════════════════════════════════════════════════════╝

🧠 MODEL DETAILS:

1. VGG16
   ├─ Size: ~550 MB
   ├─ Speed: Slow (150ms)
   ├─ Accuracy: ⭐⭐⭐⭐ (80-85%)
   ├─ Best for: Accurate classification
   └─ Usage: python main.py --mode predict --model vgg16 --image image.jpg

2. ResNet50 (RECOMMENDED) 🌟
   ├─ Size: ~100 MB
   ├─ Speed: Fast (100ms)
   ├─ Accuracy: ⭐⭐⭐⭐⭐ (85-90%)
   ├─ Best for: Balanced performance
   └─ Usage: python main.py --mode predict --model resnet50 --image image.jpg

3. MobileNetV2
   ├─ Size: ~40 MB
   ├─ Speed: Very Fast (50ms)
   ├─ Accuracy: ⭐⭐⭐⭐ (82-87%)
   ├─ Best for: Mobile/Edge devices
   └─ Usage: python main.py --mode predict --model mobilenetv2 --image image.jpg

4. EfficientNetB0
   ├─ Size: ~84 MB
   ├─ Speed: Very Fast (40ms)
   ├─ Accuracy: ⭐⭐⭐⭐⭐ (84-88%)
   ├─ Best for: Efficient & accurate
   └─ Usage: python main.py --mode predict --model efficientnetb0 --image image.jpg

════════════════════════════════════════════════════════════════════════════

🎯 RECOMMENDATION:

For most use cases: Use ResNet50
- Good balance of speed and accuracy
- Reasonable model size
- Well-tested and reliable

For mobile/edge: Use MobileNetV2
- Very lightweight
- Fast inference
- Good accuracy

For maximum accuracy: Use VGG16 or EfficientNetB0
- Highest accuracy scores
- Good for critical applications

════════════════════════════════════════════════════════════════════════════
    """
    print(info_text)


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="Smart Vision AI - Pre-trained Classification Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single prediction:   python main.py --mode predict --model resnet50 --image test.jpg
  Batch prediction:    python main.py --mode batch --model resnet50 --image-dir images/
  Compare models:      python main.py --mode compare --image test.jpg
  Model info:          python main.py --mode info
  Help:                python main.py --help
        """
    )
    
    parser.add_argument(
        '--mode',
        choices=['predict', 'batch', 'compare', 'info', 'help'],
        default='help',
        help='Execution mode'
    )
    parser.add_argument(
        '--model',
        default='resnet50',
        choices=['vgg16', 'resnet50', 'mobilenetv2', 'efficientnetb0'],
        help='Model to use (default: resnet50)'
    )
    parser.add_argument(
        '--image',
        help='Image path for prediction'
    )
    parser.add_argument(
        '--image-dir',
        help='Directory with images for batch prediction'
    )
    parser.add_argument(
        '--config',
        default='config/config.yaml',
        help='Config file path'
    )
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"❌ Config file not found: {config_path}")
        logger.info("Creating default config...")
        create_default_config(config_path)
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"❌ Error loading config: {e}")
        return
    
    # Create output directories
    Path(config['paths']['models']).mkdir(parents=True, exist_ok=True)
    Path(config['paths']['outputs']).mkdir(parents=True, exist_ok=True)
    
    # Display header
    logger.info("\n" + "="*70)
    logger.info(f"Smart Vision AI v{config['project']['version']}")
    logger.info("="*70 + "\n")
    
    # Execute mode
    if args.mode == 'predict':
        if not args.image:
            logger.error("❌ Please provide --image argument")
            logger.info("Usage: python main.py --mode predict --model resnet50 --image path/to/image.jpg")
            return
        predict_single(args.model, args.image, config)
    
    elif args.mode == 'batch':
        if not args.image_dir:
            logger.error("❌ Please provide --image-dir argument")
            logger.info("Usage: python main.py --mode batch --model resnet50 --image-dir path/to/images/")
            return
        batch_predict(args.model, args.image_dir, config)
    
    elif args.mode == 'compare':
        if not args.image:
            logger.error("❌ Please provide --image argument")
            logger.info("Usage: python main.py --mode compare --image path/to/image.jpg")
            return
        compare_models(args.image, config)
    
    elif args.mode == 'info':
        show_model_info(config)
    
    else:  # help
        show_help()


def create_default_config(config_path: Path):
    """Create default configuration file"""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    default_config = {
        'project': {
            'name': 'Smart Vision AI',
            'description': 'YOLO + Classification Pipeline',
            'version': '1.0.0'
        },
        'models': {
            'detection': {
                'name': 'yolov8n',
                'path': 'models/yolo_v8_smartvision.pt',
                'confidence': 0.3
            },
            'classification': {
                'name': 'resnet50',
                'num_classes': 1000,
                'pretrained': True
            }
        },
        'inference': {
            'confidence_threshold': 0.5,
            'max_detections': 10
        },
        'paths': {
            'models': 'models',
            'outputs': 'outputs',
            'logs': 'logs'
        }
    }
    
    with open(config_path, 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)
    
    logger.info(f"✅ Created default config at {config_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n⚠️  Process interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        sys.exit(1)