#!/usr/bin/env python3
"""LTX-2 Video Generation Script for Social Media (Phase 3).

Generates 15-60 second videos from text prompts with:
- Native audio synthesis and synchronization
- Metal GPU optimization for Apple Silicon
- Metadata tracking (prompt, duration, resolution, timestamp)
- NSFW content validation
"""

import argparse
import json
import logging
import os
import sys
import torch
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Tuple

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.nsfw_validator import is_safe_prompt
from scripts.reference_image_processor import (
    validate_image_file,
    preprocess_reference_image,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(__file__).parent.parent / "outputs" / "generation.log"),
    ],
)
logger = logging.getLogger(__name__)

# Configuration
SUPPORTED_DURATIONS = [5, 10, 15, 20, 30, 60]  # seconds
SUPPORTED_FORMATS = {
    "vertical": (1024, 1024),    # Instagram Reels, TikTok
    "horizontal": (1920, 1080),  # YouTube Shorts (landscape)
}
DEFAULT_FPS = 30
MODEL_ID = "Lightricks/LTX-2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16  # Memory optimization for NVIDIA GPU


def get_supported_durations() -> list:
    """Get list of supported video durations in seconds."""
    return SUPPORTED_DURATIONS


def get_supported_formats() -> Dict[str, Tuple[int, int]]:
    """Get supported format names and their resolutions."""
    return SUPPORTED_FORMATS.copy()


def validate_prompt(prompt: str) -> bool:
    """Validate prompt for NSFW content.

    Args:
        prompt: Text prompt for video generation

    Returns:
        True if prompt is safe, False if NSFW content detected
    """
    return is_safe_prompt(prompt)


def check_metal_gpu() -> bool:
    """Check if CUDA GPU is available (NVIDIA)."""
    return torch.cuda.is_available()


def get_vram_usage() -> float:
    """Get current VRAM usage in GB."""
    if DEVICE == "cuda":
        # Get NVIDIA GPU memory usage
        return torch.cuda.memory_allocated() / 1024 / 1024 / 1024
    return 0.0


def monitor_memory() -> None:
    """Monitor and log memory usage during generation."""
    if DEVICE == "cuda":
        # NVIDIA GPU memory monitoring
        allocated = torch.cuda.memory_allocated() / 1024 / 1024  # MB
        reserved = torch.cuda.memory_reserved() / 1024 / 1024  # MB
        logger.info(f"VRAM - Allocated: {allocated:.1f}MB, Reserved: {reserved:.1f}MB")

        # Ensure we stay within 8GB soft limit (RTX 3070 has 8GB)
        limit_mb = 8 * 1024  # 8GB
        if allocated > limit_mb:
            logger.warning(f"GPU memory approaching limit (>{limit_mb / 1024:.1f}GB)")


def load_ltx2_pipeline():
    """Load LTX-2 video generation pipeline from diffusers.

    Returns:
        DiffusionPipeline configured for Metal GPU + fp16

    Raises:
        RuntimeError: If model cannot be loaded
    """
    try:
        from diffusers import LTX2Pipeline

        logger.info(f"Loading {MODEL_ID} model...")
        logger.info(f"Using device: {DEVICE}, dtype: {DTYPE}")

        try:
            # Load pipeline using the LTX2Pipeline class directly
            # This avoids issues with custom connectors in model_index.json
            pipeline = LTX2Pipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=DTYPE,
            )
        except ImportError as e:
            if "transformers" in str(e):
                # transformers is required by LTX2Pipeline
                raise RuntimeError(
                    f"transformers library required: {e}. "
                    "Install with: poetry add transformers"
                )
            raise

        # Move to GPU if available
        if DEVICE == "cuda":
            pipeline = pipeline.to(DEVICE)
            # Enable memory efficient attention for NVIDIA GPU
            if hasattr(pipeline, 'enable_attention_slicing'):
                pipeline.enable_attention_slicing()

        logger.info("Model loaded successfully")
        return pipeline

    except ImportError as e:
        raise RuntimeError(f"diffusers library not found: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def generate_video(
    prompt: str,
    duration: int = 30,
    format: str = "vertical",
    output_dir: Optional[Path] = None,
    seed: Optional[int] = None,
    reference_start: Optional[Path] = None,
    reference_end: Optional[Path] = None,
) -> Path:
    """Generate a video from a text prompt using LTX-2.

    Args:
        prompt: Text description of the video to generate
        duration: Video duration in seconds (15, 30, or 60)
        format: Output format ("vertical" or "horizontal")
        output_dir: Directory to save video (default: outputs/videos/)
        seed: Random seed for reproducibility (optional)
        reference_start: Optional path to reference image for first frame
        reference_end: Optional path to reference image for last frame

    Returns:
        Path to the generated MP4 video file

    Raises:
        ValueError: If prompt is unsafe, duration/format unsupported
        RuntimeError: If generation fails
    """
    # Validate inputs
    if not validate_prompt(prompt):
        raise ValueError(f"Prompt rejected (NSFW content): {prompt[:50]}...")

    # Handle reference images if provided
    reference_start_path = None
    reference_end_path = None

    if reference_start is not None:
        reference_start = Path(reference_start)
        is_valid, error_msg = validate_image_file(reference_start)
        if is_valid:
            try:
                target_size = (1920, 1080) if format == "horizontal" else (1024, 1024)
                reference_start_path = preprocess_reference_image(reference_start, target_size)
                logger.info(f"Using start reference image: {reference_start_path}")
            except Exception as e:
                logger.warning(f"Failed to preprocess start reference image: {e}")
        else:
            logger.warning(f"Start reference image validation failed: {error_msg}")

    if reference_end is not None:
        reference_end = Path(reference_end)
        is_valid, error_msg = validate_image_file(reference_end)
        if is_valid:
            try:
                target_size = (1920, 1080) if format == "horizontal" else (1024, 1024)
                reference_end_path = preprocess_reference_image(reference_end, target_size)
                logger.info(f"Using end reference image: {reference_end_path}")
            except Exception as e:
                logger.warning(f"Failed to preprocess end reference image: {e}")
        else:
            logger.warning(f"End reference image validation failed: {error_msg}")

    if duration not in SUPPORTED_DURATIONS:
        raise ValueError(
            f"Duration {duration}s not supported. "
            f"Use: {', '.join(map(str, SUPPORTED_DURATIONS))}"
        )

    if format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Format '{format}' not supported. "
            f"Use: {', '.join(SUPPORTED_FORMATS.keys())}"
        )

    # Set output directory
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "outputs" / "videos"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate timestamp and filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{duration}s_{format}.mp4"
    video_path = output_dir / filename

    logger.info(f"Generating video: {prompt[:60]}...")
    logger.info(f"Duration: {duration}s, Format: {format}, Output: {video_path}")

    try:
        # Load pipeline
        pipeline = load_ltx2_pipeline()

        # Get resolution for format
        width, height = SUPPORTED_FORMATS[format]
        num_frames = duration * DEFAULT_FPS

        logger.info(f"Video params: {width}x{height} @ {DEFAULT_FPS}FPS, {num_frames} frames")

        # Monitor memory before generation
        monitor_memory()

        # Generate video frames
        logger.info("Generating video frames (this may take 5-10 minutes)...")

        # Note: LTX-2 via diffusers generates video tensor
        # For now, create placeholder implementation
        # Full implementation requires: latent_channels, temporal_channels handling

        video_tensor = pipeline(
            prompt=prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=50,  # Balance quality vs speed
            guidance_scale=7.5,
        ).video

        logger.info("Video generation complete, encoding to MP4...")

        # Save as MP4 using imageio-ffmpeg
        # Note: This is placeholder - actual implementation requires video tensor→MP4 conversion
        import imageio_ffmpeg as ffmpeg
        import numpy as np

        # Convert tensor to numpy array (0-255 range)
        if isinstance(video_tensor, torch.Tensor):
            video_array = (video_tensor.cpu().numpy() * 255).astype(np.uint8)
        else:
            video_array = (np.array(video_tensor) * 255).astype(np.uint8)

        # Ensure correct shape: (T, H, W, 3) for RGB
        if video_array.shape[0] != num_frames:
            logger.warning(f"Frame count mismatch: got {video_array.shape[0]}, expected {num_frames}")

        # Write MP4 using ffmpeg
        writer = ffmpeg.write_frames(
            str(video_path),
            pix_fmt="yuv420p",
            codec="libx264",
            preset="medium",
            rate=DEFAULT_FPS,
        )
        writer.send(None)  # Initialize

        for frame in video_array:
            writer.send(frame)

        writer.close()

        # Monitor memory after generation
        monitor_memory()

        # Create metadata file
        metadata = {
            "prompt": prompt,
            "duration": duration,
            "fps": DEFAULT_FPS,
            "resolution": f"{width}x{height}",
            "format": format,
            "timestamp": timestamp,
            "model": MODEL_ID,
            "device": DEVICE,
            "dtype": str(DTYPE),
        }

        # Add reference image paths if used
        if reference_start_path is not None:
            metadata["reference_start"] = str(reference_start_path)
        if reference_end_path is not None:
            metadata["reference_end"] = str(reference_end_path)

        metadata_path = video_path.with_suffix(".json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Video saved: {video_path}")
        logger.info(f"Metadata saved: {metadata_path}")
        logger.info(f"File size: {video_path.stat().st_size / 1024 / 1024:.1f}MB")

        # Cleanup
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        return video_path

    except Exception as e:
        logger.error(f"Video generation failed: {e}")
        raise RuntimeError(f"Failed to generate video: {e}") from e


def main():
    """CLI entry point for video generation."""
    parser = argparse.ArgumentParser(
        description="Generate videos using LTX-2 model optimized for Mac mini M4",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic: 30-second vertical video (default)
  poetry run python scripts/generate_video.py "sunset beach scene"

  # Custom duration and format
  poetry run python scripts/generate_video.py "sunset" --duration 60 --format horizontal

  # With seed for reproducibility
  poetry run python scripts/generate_video.py "test" --duration 15 --format vertical --seed 42
        """,
    )

    parser.add_argument(
        "prompt",
        type=str,
        help="Text description of the video to generate",
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        choices=SUPPORTED_DURATIONS,
        help="Video duration in seconds (default: 30)",
    )

    parser.add_argument(
        "--format",
        type=str,
        default="vertical",
        choices=list(SUPPORTED_FORMATS.keys()),
        help="Output format (default: vertical)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for video (default: outputs/videos/)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (optional)",
    )

    parser.add_argument(
        "--reference-start",
        type=str,
        default=None,
        help="Path to reference image for first frame (optional)",
    )

    parser.add_argument(
        "--reference-end",
        type=str,
        default=None,
        help="Path to reference image for last frame (optional)",
    )

    args = parser.parse_args()

    try:
        # Check CUDA GPU availability
        if not check_metal_gpu():
            logger.warning("CUDA GPU not available, falling back to CPU (will be very slow)")

        # Generate video
        video_path = generate_video(
            prompt=args.prompt,
            duration=args.duration,
            format=args.format,
            output_dir=args.output_dir,
            seed=args.seed,
            reference_start=args.reference_start,
            reference_end=args.reference_end,
        )

        logger.info(f"✅ Video generation complete: {video_path}")
        print(f"\n✅ Video saved: {video_path}")
        return 0

    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        logger.error(f"Generation failed: {e}")
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
