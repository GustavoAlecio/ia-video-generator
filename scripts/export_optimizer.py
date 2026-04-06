"""Export optimizer for social media platforms - Phase 5."""

import logging
from pathlib import Path
from typing import Tuple
import subprocess

try:
    from PIL import Image
except ImportError:
    Image = None

logger = logging.getLogger(__name__)

# Platform specs: (width, height, format)
PLATFORM_SPECS = {
    "instagram": {"width": 1080, "height": 1920, "format": "JPEG"},
    "tiktok": {"width": 1080, "height": 1920, "format": "JPEG"},
}


def get_platform_spec(platform: str) -> dict:
    """Get resolution and format for platform."""
    if platform not in PLATFORM_SPECS:
        raise ValueError(f"Unsupported platform: {platform}")
    return PLATFORM_SPECS[platform]


def optimize_image(image_path: Path, platform: str) -> Path:
    """Optimize image for platform (resize, format conversion).

    Args:
        image_path: Path to original image
        platform: Target platform (instagram, tiktok)

    Returns:
        Path to optimized image
    """
    if Image is None:
        logger.warning("PIL not available, skipping image optimization")
        return image_path

    spec = get_platform_spec(platform)
    width, height = spec["width"], spec["height"]

    try:
        img = Image.open(image_path)

        # Resize with aspect ratio preservation (center crop)
        img.thumbnail((width, height), Image.Resampling.LANCZOS)

        # Create new image with target dimensions and paste resized
        new_img = Image.new("RGB", (width, height), color="white")
        offset = ((width - img.width) // 2, (height - img.height) // 2)
        new_img.paste(img, offset)

        # Save optimized
        output_path = image_path.parent / f"{platform}_{image_path.name}"
        new_img.save(output_path, format=spec["format"], quality=95)

        logger.info(f"Optimized image for {platform}: {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"Image optimization failed: {e}")
        return image_path


def optimize_video(video_path: Path, platform: str) -> Path:
    """Optimize video for platform (resize, transcode).

    Args:
        video_path: Path to original video
        platform: Target platform (instagram, tiktok)

    Returns:
        Path to optimized video
    """
    spec = get_platform_spec(platform)
    width, height = spec["width"], spec["height"]

    try:
        output_path = video_path.parent / f"{platform}_{video_path.name}"

        # Use ffmpeg for resize + transcode
        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-y",
            str(output_path)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            logger.error(f"FFmpeg error: {result.stderr}")
            return video_path

        logger.info(f"Optimized video for {platform}: {output_path}")
        return output_path

    except subprocess.TimeoutExpired:
        logger.error("Video optimization timed out")
        return video_path
    except Exception as e:
        logger.error(f"Video optimization failed: {e}")
        return video_path


def optimize_for_platform(file_path: Path, platform: str) -> Path:
    """Optimize file (image or video) for social media platform.

    Args:
        file_path: Path to file (image or video)
        platform: Target platform (instagram, tiktok)

    Returns:
        Path to optimized file

    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If platform is unsupported
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Validate platform first (raises ValueError if unsupported)
    get_platform_spec(platform)

    # Detect file type
    if file_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
        return optimize_image(file_path, platform)
    elif file_path.suffix.lower() in ['.mp4', '.mov', '.avi']:
        return optimize_video(file_path, platform)
    else:
        logger.warning(f"Unknown file type: {file_path.suffix}")
        return file_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Export optimizer module ready")
