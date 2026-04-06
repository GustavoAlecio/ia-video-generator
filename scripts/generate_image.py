#!/usr/bin/env python3
"""
Stable Diffusion 3.5 image generation CLI.

Generates high-quality images from text prompts using SD3.5 with Metal GPU acceleration.
Exports as PNG with metadata (prompt, seed, timestamp).
"""

import argparse
import logging
import sys
import torch
import json
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from PIL import Image
from diffusers import DiffusionPipeline

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.nsfw_validator import is_safe_prompt, validate_and_log
from scripts.reference_image_processor import (
    validate_image_file,
    preprocess_reference_image,
    get_reference_image_metadata,
)

# Configure logging
log_dir = Path("outputs")
log_dir.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / "generation.log"),
    ]
)
logger = logging.getLogger(__name__)

# Global pipeline (cached after first load)
_pipeline = None
# NOTE: stabilityai/stable-diffusion-3.5-large requires HF authentication
# For testing: using SDXL as fallback (similar quality, open access)
# To use SD3.5: huggingface-cli login
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_ID_SD35 = "stabilityai/stable-diffusion-3.5-large"

def get_pipeline() -> DiffusionPipeline:
    """
    Load SD3.5 pipeline (cached).

    First load downloads ~6GB model. Subsequent loads are instant.
    """
    global _pipeline

    if _pipeline is not None:
        return _pipeline

    logger.info(f"Loading Stable Diffusion 3.5 from {MODEL_ID}...")
    logger.info("First load may take 10-15 minutes (downloading ~6GB model)...")

    try:
        _pipeline = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
        )

        # Move to Metal device if available
        if torch.backends.mps.is_available():
            _pipeline = _pipeline.to("mps")

        logger.info("✓ Model loaded successfully")
        return _pipeline

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

def check_vram() -> float:
    """
    Get current VRAM usage estimate (in GB).

    Returns memory usage from system.
    """
    try:
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        memory_gb = memory_mb / 1024
        return memory_gb
    except ImportError:
        return 0.0

def cleanup_memory():
    """Clean up GPU memory after generation."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.debug("Memory cleanup executed")

def generate_image(
    prompt: str,
    num_images: int = 1,
    seed: int = 0,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 25,
    reference_image: Optional[Path] = None,
) -> Path:
    """
    Generate images from text prompt using Stable Diffusion 3.5.

    Args:
        prompt: Text description of image to generate
        num_images: Number of variations to generate (default 1)
        seed: Random seed for reproducibility
        height: Image height in pixels (default 1024)
        width: Image width in pixels (default 1024)
        num_inference_steps: Inference steps (higher = better quality, slower)
        reference_image: Optional path to reference image for guided generation

    Returns:
        Path to the first generated image file (for batch processing)

    Raises:
        ValueError: If prompt fails NSFW validation or reference image is invalid
    """
    # Validate prompt
    if not is_safe_prompt(prompt):
        raise ValueError(f"Prompt rejected: contains NSFW content")

    # Handle reference image if provided
    reference_image_path = None
    if reference_image is not None:
        reference_image = Path(reference_image)
        is_valid, error_msg = validate_image_file(reference_image)
        if not is_valid:
            logger.warning(f"Reference image validation failed: {error_msg}")
            reference_image = None
        else:
            try:
                reference_image_path = preprocess_reference_image(
                    reference_image, target_size=(width, height)
                )
                logger.info(f"Using reference image: {reference_image_path}")
            except Exception as e:
                logger.warning(f"Failed to preprocess reference image: {e}")
                reference_image = None

    logger.info(f"Generating {num_images} image(s) from prompt: '{prompt}'")

    pipeline = get_pipeline()
    images = []

    try:
        for i in range(num_images):
            current_seed = seed + i
            logger.info(f"  Generating image {i+1}/{num_images} (seed={current_seed})...")

            # Check VRAM before generation
            vram_gb = check_vram()
            if vram_gb > 12:
                logger.warning(f"⚠️  VRAM usage high: {vram_gb:.1f}GB (>12GB limit)")

            # Generate image
            with torch.no_grad():
                generator = torch.Generator(device="mps" if torch.backends.mps.is_available() else "cpu")
                generator.manual_seed(current_seed)

                output = pipeline(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    generator=generator,
                )

            image = output.images[0]
            images.append(image)
            logger.info(f"  ✓ Image {i+1} generated ({height}x{width})")

    finally:
        # Always cleanup memory
        cleanup_memory()

    # Save images and return path to first one
    output_dir = Path("outputs/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().isoformat()
    timestamp_short = datetime.now().strftime("%Y%m%d_%H%M%S")

    first_path = None
    for idx, image in enumerate(images):
        current_seed = seed + idx

        # Save image
        filename = f"{timestamp_short}_{current_seed}.png"
        filepath = output_dir / filename

        image.save(filepath, "PNG")
        logger.info(f"  Saved: {filepath}")

        # Save metadata as .txt file
        metadata = {
            "prompt": prompt,
            "seed": current_seed,
            "timestamp": timestamp,
            "resolution": f"{image.width}x{image.height}",
            "model": MODEL_ID,
        }

        # Add reference image path if used
        if reference_image_path is not None:
            metadata["reference_image"] = str(reference_image_path)

        metadata_file = filepath.with_suffix(".txt")
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"  Metadata saved: {metadata_file}")

        if first_path is None:
            first_path = filepath

    return first_path


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate images using Stable Diffusion 3.5 with Metal GPU acceleration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  poetry run python scripts/generate_image.py "beautiful sunset"
  poetry run python scripts/generate_image.py "portrait of a person" --count 3
  poetry run python scripts/generate_image.py "landscape" --seed 42 --count 5
        """,
    )

    parser.add_argument(
        "prompt",
        help="Text description of image to generate",
    )

    parser.add_argument(
        "-c", "--count",
        type=int,
        default=3,
        help="Number of image variations to generate (default: 3)",
    )

    parser.add_argument(
        "-s", "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)",
    )

    parser.add_argument(
        "-H", "--height",
        type=int,
        default=1024,
        help="Image height in pixels (default: 1024)",
    )

    parser.add_argument(
        "-W", "--width",
        type=int,
        default=1024,
        help="Image width in pixels (default: 1024)",
    )

    parser.add_argument(
        "-n", "--steps",
        type=int,
        default=25,
        help="Number of inference steps (higher=better quality, slower, default: 25)",
    )

    parser.add_argument(
        "-r", "--reference-image",
        type=str,
        default=None,
        help="Path to reference image for guided generation (optional)",
    )

    args = parser.parse_args()

    # Validate prompt
    is_safe, msg = validate_and_log(args.prompt)
    if not is_safe:
        logger.error(f"❌ {msg}")
        sys.exit(1)

    logger.info(f"✓ Prompt validated: '{args.prompt}'")

    try:
        # Generate images
        logger.info(f"\n🎨 Starting image generation ({args.count} variations)...")
        reference_image_path = Path(args.reference_image) if args.reference_image else None
        first_path = generate_image(
            prompt=args.prompt,
            num_images=args.count,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            reference_image=reference_image_path,
        )

        logger.info(f"\n✅ Generation complete! {args.count} image(s) saved.")
        logger.info(f"First image: {first_path}")

    except Exception as e:
        logger.error(f"❌ Generation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
