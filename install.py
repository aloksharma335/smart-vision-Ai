"""
Installation script with better error handling
"""

import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Run command with error handling"""
    print(f"\n{'='*70}")
    print(f"[*] {description}")
    print(f"{'='*70}")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        print(f"✅ {description} - Success!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - Failed!")
        print(f"Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("Smart Vision AI - Dependency Installation")
    print("="*70)
    
    # Step 1: Upgrade pip
    if not run_command(
        "python -m pip install --upgrade pip setuptools wheel",
        "Step 1/3: Upgrading pip, setuptools, wheel"
    ):
        print("Failed to upgrade pip. Continue anyway...")
    
    # Step 2: Install requirements with longer timeout
    if not run_command(
        "pip install --default-timeout=1000 -r requirements.txt --retries 5",
        "Step 2/3: Installing required packages"
    ):
        print("❌ Failed to install packages. Try one of these:")
        print("\nOption A: Retry with different PyPI mirror:")
        print("  pip install -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt")
        print("\nOption B: Install packages one by one:")
        print("  pip install torch torchvision ultralytics opencv-python numpy pandas")
        return False
    
    # Step 3: Verify installation
    print(f"\n{'='*70}")
    print("Step 3/3: Verifying installation")
    print(f"{'='*70}")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__} - OK")
    except ImportError:
        print("❌ PyTorch - Not installed")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV {cv2.__version__} - OK")
    except ImportError:
        print("❌ OpenCV - Not installed")
        return False
    
    try:
        from ultralytics import YOLO
        print(f"✅ YOLOv8 - OK")
    except ImportError:
        print("❌ YOLOv8 - Not installed")
        return False
    
    try:
        import yaml
        print(f"✅ PyYAML - OK")
    except ImportError:
        print("❌ PyYAML - Not installed")
        return False
    
    print("\n" + "="*70)
    print("✅ ALL DEPENDENCIES INSTALLED SUCCESSFULLY!")
    print("="*70)
    print("\nNext steps:")
    print("1. Test installation: python main.py --mode info")
    print("2. Run prediction: python main.py --mode predict --model resnet50 --image test.jpg")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)