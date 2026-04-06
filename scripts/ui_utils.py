"""UI utilities for Gradio web interface - Phase 4."""

import json
import torch
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime


def get_gpu_status() -> bool:
    """Check if Metal GPU is available.

    Returns:
        True if Metal GPU available, False otherwise
    """
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def monitor_disk_space() -> Dict[str, float]:
    """Monitor disk space used by generated files.

    Returns:
        Dict with keys: total_gb, images_gb, videos_gb, percentage
    """
    outputs_dir = Path(__file__).parent.parent / "outputs"

    images_dir = outputs_dir / "images"
    videos_dir = outputs_dir / "videos"

    # Get total size for each directory
    images_size = get_dir_size(images_dir)
    videos_size = get_dir_size(videos_dir)

    images_gb = images_size / (1024 ** 3)
    videos_gb = videos_size / (1024 ** 3)
    total_gb = images_gb + videos_gb

    # Estimate percentage of 16GB system memory used
    percentage = (total_gb / 16.0) * 100

    return {
        "total_gb": round(total_gb, 2),
        "images_gb": round(images_gb, 2),
        "videos_gb": round(videos_gb, 2),
        "percentage": round(percentage, 1),
    }


def get_dir_size(path: Path) -> float:
    """Calculate total size of directory in bytes.

    Args:
        path: Directory path

    Returns:
        Size in bytes
    """
    if not path.exists():
        return 0.0

    total = 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    except (OSError, PermissionError):
        pass

    return float(total)


def format_file_size(size_bytes: float) -> str:
    """Format byte size to human-readable string.

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted string (e.g., "1.5 GB", "250 MB")
    """
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def get_history() -> List[Dict]:
    """Get last 5 generated images and videos.

    Returns:
        List of dicts with: type, path, prompt, timestamp, thumbnail_path
    """
    outputs_dir = Path(__file__).parent.parent / "outputs"
    history = []

    # Collect all generations with metadata
    generations = []

    # Images
    images_dir = outputs_dir / "images"
    if images_dir.exists():
        for img_file in sorted(images_dir.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True):
            # Get metadata from adjacent .txt file
            meta_file = img_file.with_suffix(".txt")
            if meta_file.exists():
                try:
                    with open(meta_file) as f:
                        meta = f.read()
                    timestamp = img_file.stat().st_mtime
                    generations.append({
                        "type": "image",
                        "path": str(img_file),
                        "timestamp": timestamp,
                        "metadata": meta,
                    })
                except Exception:
                    pass

    # Videos
    videos_dir = outputs_dir / "videos"
    if videos_dir.exists():
        for vid_file in sorted(videos_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            # Get metadata from adjacent .json file
            meta_file = vid_file.with_suffix(".json")
            if meta_file.exists():
                try:
                    with open(meta_file) as f:
                        meta = json.load(f)
                    timestamp = vid_file.stat().st_mtime
                    generations.append({
                        "type": "video",
                        "path": str(vid_file),
                        "timestamp": timestamp,
                        "metadata": meta,
                    })
                except Exception:
                    pass

    # Sort by timestamp (newest first) and take last 5
    generations.sort(key=lambda x: x["timestamp"], reverse=True)

    for gen in generations[:5]:
        timestamp_str = datetime.fromtimestamp(gen["timestamp"]).strftime("%Y-%m-%d %H:%M")

        if gen["type"] == "image":
            prompt = gen["metadata"].split("\n")[0].replace("Prompt: ", "")
        else:  # video
            prompt = gen["metadata"].get("prompt", "")

        history.append({
            "type": gen["type"],
            "path": gen["path"],
            "prompt": prompt[:50] + "..." if len(prompt) > 50 else prompt,
            "timestamp": timestamp_str,
        })

    return history


def get_gpu_info() -> str:
    """Get human-readable GPU status.

    Returns:
        Status string for UI display
    """
    if get_gpu_status():
        return "✅ Metal GPU Available (M4)"
    else:
        return "❌ Metal GPU Unavailable (will use CPU - slow)"


if __name__ == "__main__":
    # Test utilities
    print("GPU Status:", get_gpu_info())
    print("Disk Space:", monitor_disk_space())
    print("History (last 5):", get_history())
