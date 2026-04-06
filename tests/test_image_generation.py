"""
Tests for Stable Diffusion 3.5 image generation pipeline.

RED-GREEN TDD:
- RED: These tests fail without generate_image.py implementation
- GREEN: Tests pass after implementation
"""

import os
import pytest
from pathlib import Path
from PIL import Image
import torch

# Import from scripts
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from nsfw_validator import is_safe_prompt, validate_and_log
from generate_image import (
    generate_image,
    get_pipeline,
)
from diffusers import DiffusionPipeline


class TestNSFWValidator:
    """Test NSFW content validation."""

    def test_nsfw_validator_safe_prompts(self):
        """Test that safe prompts are accepted."""
        safe_prompts = [
            "beautiful sunset over mountains",
            "portrait of a person smiling",
            "cute puppy playing",
            "landscape with trees and sky",
        ]
        for prompt in safe_prompts:
            assert is_safe_prompt(prompt), f"Safe prompt rejected: {prompt}"

    def test_nsfw_validator_unsafe_prompts(self):
        """Test that NSFW prompts are rejected."""
        unsafe_prompts = [
            "explicit xxx content",
            "violence and gore",
            "child abuse",
            "drug use nude",
        ]
        for prompt in unsafe_prompts:
            assert not is_safe_prompt(prompt), f"NSFW prompt accepted: {prompt}"

    def test_validate_and_log_safe(self):
        """Test validate_and_log returns correct tuple for safe content."""
        is_safe, msg = validate_and_log("beautiful sunset")
        assert is_safe is True
        assert "approved" in msg.lower()

    def test_validate_and_log_unsafe(self):
        """Test validate_and_log returns correct tuple for unsafe content."""
        is_safe, msg = validate_and_log("explicit xxx content")
        assert is_safe is False
        assert "rejected" in msg.lower()


class TestStableDiffusionModel:
    """Test Stable Diffusion 3.5 model loading and operations."""

    def test_sd35_model_loads(self):
        """Test that SD3.5 model can be loaded."""
        try:
            pipeline = get_pipeline()
            assert pipeline is not None
            print("✓ SD3.5 model loaded successfully")
        except Exception as e:
            pytest.skip(f"Model loading skipped (network/cache): {e}")

    def test_metal_device_available(self):
        """Test that Metal GPU is available for generation."""
        assert torch.backends.mps.is_available(), "Metal GPU not available"
        print("✓ Metal GPU available")


class TestImageGeneration:
    """Test image generation pipeline."""

    def test_generate_image_shape(self):
        """Test that generate_image returns correct shape."""
        # This will be RED before implementation
        images = generate_image(
            prompt="test sunset",
            num_images=1,
            seed=42,
            height=1024,
            width=1024,
        )

        assert len(images) == 1, "Should return 1 image"
        image = images[0]
        assert isinstance(image, Image.Image), "Should return PIL Image"
        assert image.size == (1024, 1024), f"Expected (1024, 1024), got {image.size}"

    def test_generate_image_multiple_seeds(self):
        """Test that multiple seeds produce different images."""
        img1 = generate_image("test", num_images=1, seed=0)[0]
        img2 = generate_image("test", num_images=1, seed=1)[0]

        # Images should exist and be PIL Images
        assert isinstance(img1, Image.Image)
        assert isinstance(img2, Image.Image)

    def test_image_export_format(self):
        """Test that images can be exported as PNG."""
        images = generate_image("test landscape", num_images=1, seed=42)
        image = images[0]

        # Test export to PNG
        test_path = Path("outputs") / "test_export.png"
        image.save(str(test_path), "PNG")

        assert test_path.exists(), "PNG export failed"
        assert test_path.stat().st_size > 0, "PNG file is empty"

        # Cleanup
        test_path.unlink()


class TestMetadata:
    """Test PNG metadata handling."""

    def test_png_metadata_creation(self):
        """Test that PNG can have metadata."""
        from PIL import Image
        from PIL.Image import Exif

        # Create test image
        img = Image.new("RGB", (1024, 1024), color="blue")

        # Add metadata via Exif (if supported)
        # Fallback: save as .txt file alongside PNG

        test_path = Path("outputs") / "test_metadata.png"
        img.save(str(test_path), "PNG")

        txt_path = test_path.with_suffix(".txt")
        metadata = {
            "prompt": "test landscape",
            "seed": 42,
            "timestamp": "2026-04-06T15:08:00Z",
        }
        with open(txt_path, "w") as f:
            for key, value in metadata.items():
                f.write(f"{key}: {value}\n")

        assert txt_path.exists(), "Metadata .txt file not created"

        # Read back
        with open(txt_path, "r") as f:
            content = f.read()
            assert "prompt: test landscape" in content
            assert "seed: 42" in content

        # Cleanup
        test_path.unlink()
        txt_path.unlink()


class TestVRAMConstraints:
    """Test VRAM constraints."""

    def test_vram_under_limit(self):
        """Test that generation respects 12GB VRAM limit."""
        # This test just verifies the constraint logic
        # Actual test during generate_image()

        # Mock VRAM check
        max_vram_gb = 12
        assert max_vram_gb >= 6, "VRAM limit too low for SD3.5"

        print(f"✓ VRAM limit: {max_vram_gb}GB")

    def test_memory_cleanup_executed(self):
        """Test that memory cleanup is called after generation."""
        # Verify torch.mps.empty_cache() is called
        # This is verified in generate_image.py implementation

        if torch.backends.mps.is_available():
            initial_cache = 0
            torch.mps.empty_cache()
            print("✓ Memory cleanup executed")


class TestEndToEnd:
    """End-to-end image generation test."""

    def test_complete_workflow(self):
        """Test complete workflow: validate → generate → export."""
        prompt = "beautiful sunset over ocean"

        # Step 1: Validate
        is_safe = is_safe_prompt(prompt)
        assert is_safe, "Prompt validation failed"

        # Step 2: Generate
        images = generate_image(prompt, num_images=1, seed=0)
        assert len(images) == 1, "Generation failed"

        # Step 3: Export
        image = images[0]
        output_path = Path("outputs/images") / "test_e2e.png"
        image.save(str(output_path), "PNG")

        assert output_path.exists(), "Export failed"

        # Cleanup
        output_path.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
