"""Tests for LTX-2 video generation pipeline (Phase 3)."""

import os
import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# Add scripts directory to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import NSFW validator from Phase 2
from scripts.nsfw_validator import is_safe_prompt

# Import functions to test (will be implemented in task #26)
try:
    from scripts.generate_video import (
        generate_video,
        validate_prompt,
        get_supported_durations,
        get_supported_formats,
    )
except ImportError:
    # Functions not yet implemented (RED phase)
    generate_video = None
    validate_prompt = None
    get_supported_durations = None
    get_supported_formats = None


class TestNSFWValidator:
    """Test NSFW validation (reuse from Phase 2)."""

    def test_nsfw_validator_imports(self):
        """Verify NSFW validator from Phase 2 is available."""
        assert callable(is_safe_prompt), "is_safe_prompt should be callable"

    def test_nsfw_rejects_explicit_content(self):
        """NSFW validator rejects explicit content."""

        unsafe_prompts = [
            "explicit sexual content",
            "violence and gore",
            "child abuse",
            "cocaine use tutorial",
            "hate speech and racism",
        ]

        for prompt in unsafe_prompts:
            is_safe = is_safe_prompt(prompt)
            assert not is_safe, f"Should reject: {prompt}"

    def test_nsfw_accepts_safe_content(self):
        """NSFW validator accepts safe content."""
        safe_prompts = [
            "beautiful sunset over mountains",
            "professional office environment",
            "family gathering at beach",
            "cooking recipe video",
            "nature documentary scene",
        ]

        for prompt in safe_prompts:
            is_safe = is_safe_prompt(prompt)
            assert is_safe, f"Should accept: {prompt}"


class TestVideoGenerationImports:
    """Test that video generation module can be imported (RED phase)."""

    def test_module_imports(self):
        """Video generation module should be importable after implementation."""
        # This will fail in RED phase (module not yet created)
        pytest.skip("Video generation module not yet implemented (task #26)")


class TestModelLoading:
    """Test LTX-2 model loading capability."""

    def test_diffusers_available(self):
        """Verify diffusers library is installed."""
        import diffusers

        assert hasattr(diffusers, "DiffusionPipeline")

    @pytest.mark.skip(reason="LTX-2 model loading test - RED phase")
    def test_ltx2_model_loads(self):
        """LTX-2 model should load via diffusers."""
        # RED: This test will fail until task #26 implements generate_video
        assert generate_video is not None, "generate_video not yet implemented"

        # Would test: pipeline = diffusers.DiffusionPipeline.from_pretrained("Lightricks/LTX-2")
        # assert pipeline is not None


class TestVideoGeneration:
    """Test video generation pipeline (RED phase)."""

    @pytest.mark.skip(reason="Video generation not yet implemented - task #26")
    def test_generate_video_returns_path(self):
        """generate_video should return a Path to the generated video."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_video(
                prompt="test sunset",
                duration=15,
                format="vertical",
                output_dir=tmpdir,
            )

            assert result is not None, "generate_video should return a path"
            assert isinstance(result, Path), "Result should be a Path object"
            assert result.exists(), "Generated video file should exist"
            assert result.suffix == ".mp4", "Should generate MP4 files"


class TestVideoMetadata:
    """Test video metadata generation."""

    @pytest.mark.skip(reason="Video generation not yet implemented - task #26")
    def test_video_metadata_json(self):
        """Video should have adjacent .json metadata file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_video(
                prompt="test beach scene",
                duration=30,
                format="horizontal",
                output_dir=tmpdir,
            )

            metadata_path = result.with_suffix(".json")
            assert metadata_path.exists(), "Metadata .json file should exist"

            with open(metadata_path) as f:
                metadata = json.load(f)

            required_keys = ["prompt", "duration", "fps", "resolution", "timestamp"]
            for key in required_keys:
                assert key in metadata, f"Metadata should include '{key}'"


class TestSupportedDurations:
    """Test supported video durations."""

    @pytest.mark.skip(reason="Implementation pending - task #26")
    def test_supported_durations_exist(self):
        """Should support 15s, 30s, 60s durations."""
        # RED: Will fail until get_supported_durations implemented
        assert get_supported_durations is not None

        durations = get_supported_durations()
        assert 15 in durations, "Should support 15s"
        assert 30 in durations, "Should support 30s"
        assert 60 in durations, "Should support 60s"

    @pytest.mark.skip(reason="Video generation not yet implemented - task #26")
    def test_all_durations_generate(self):
        """All supported durations should generate valid videos."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for duration in [15, 30, 60]:
                result = generate_video(
                    prompt="test video",
                    duration=duration,
                    format="vertical",
                    output_dir=tmpdir,
                )

                assert result.exists(), f"Should generate video for {duration}s"
                # Would verify actual duration matches


class TestSupportedFormats:
    """Test supported video formats and resolutions."""

    @pytest.mark.skip(reason="Implementation pending - task #26")
    def test_supported_formats_exist(self):
        """Should support vertical and horizontal formats."""
        # RED: Will fail until get_supported_formats implemented
        assert get_supported_formats is not None

        formats = get_supported_formats()
        assert "vertical" in formats, "Should support vertical format"
        assert "horizontal" in formats, "Should support horizontal format"

    @pytest.mark.skip(reason="Video generation not yet implemented - task #26")
    def test_format_resolutions(self):
        """Formats should have correct resolutions."""
        formats = get_supported_formats()

        assert formats["vertical"] == (1024, 1024), "Vertical: 1024x1024"
        assert formats["horizontal"] == (1920, 1080), "Horizontal: 1920x1080"


class TestVRAMMonitoring:
    """Test VRAM usage during generation."""

    def test_torch_mps_available(self):
        """Metal GPU should be available on Apple Silicon."""
        assert torch.backends.mps.is_available(), "Metal GPU should be available"

    @pytest.mark.skip(reason="Video generation not yet implemented - task #26")
    def test_vram_under_12gb(self):
        """Generation should use ≤12GB VRAM on Mac mini M4."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # RED: Will test VRAM monitoring once generate_video is implemented
            result = generate_video(
                prompt="test video",
                duration=30,
                format="vertical",
                output_dir=tmpdir,
            )

            # Would monitor torch.mps stats to verify ≤12GB usage


class TestPromptValidation:
    """Test prompt validation and sanitization."""

    @pytest.mark.skip(reason="Implementation pending - task #26")
    def test_prompt_validation_with_nsfw(self):
        """Prompt validation should check NSFW content."""
        assert validate_prompt is not None

        safe = validate_prompt("beautiful sunset")
        assert safe is True, "Safe prompt should pass"

        # Note: actual NSFW content testing handled in TestNSFWValidator


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
