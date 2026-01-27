from pathlib import Path
import shutil
import torch
import os

def clear_torch_hub_checkpoints():
    """Clear Torch Hub cache to fix corrupted pre-trained weight downloads"""
    print("🧹 Starting Torch Hub cache cleanup...")
    try:
        hub_dir = Path(torch.hub.get_dir())
    except Exception:
        hub_dir = Path.home() / ".cache" / "torch" / "hub"
    
    ckpt_dir = hub_dir / "checkpoints"
    
    if ckpt_dir.exists():
        try:
            shutil.rmtree(ckpt_dir)
            print(f"✅ Successfully removed corrupted cache: {ckpt_dir}")
        except Exception as e:
            print(f"❌ Error removing folder: {e}")
            print("Try running the script as Administrator or manually delete the folder above.")
    else:
        print("ℹ️ No torch checkpoints folder found. Cache is already clean.")

if __name__ == "__main__":
    clear_torch_hub_checkpoints()
    print("🚀 You can now restart the training script.")