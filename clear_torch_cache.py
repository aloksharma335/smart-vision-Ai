from pathlib import Path
import shutil
import torch

def clear_torch_hub_checkpoints():
    try:
        hub_dir = Path(torch.hub.get_dir())
    except Exception:
        hub_dir = Path.home() / ".cache" / "torch" / "hub"
    ckpt_dir = hub_dir / "checkpoints"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"Removed: {ckpt_dir}")
    else:
        print("No torch checkpoints folder found.")

if __name__ == "__main__":
    clear_torch_hub_checkpoints()