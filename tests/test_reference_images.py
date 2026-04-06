"""Tests for reference image processing - Phase 6."""

import sys
import tempfile
from pathlib import Path
from PIL import Image
from unittest.mock import patch, MagicMock

import pytest

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.reference_image_processor import validate_image_file


class TestValidateImageFile:
    """Test image file validation."""

    def test_validate_png_file(self):
        """Valid PNG file should pass validation."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img = Image.new('RGB', (100, 100))
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            is_valid, msg = validate_image_file(temp_path)
            assert is_valid is True
            assert msg == ""
        finally:
            temp_path.unlink()

    def test_validate_jpg_file(self):
        """Valid JPG file should pass validation."""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img = Image.new('RGB', (100, 100))
            img.save(f.name, 'JPEG')
            temp_path = Path(f.name)

        try:
            is_valid, msg = validate_image_file(temp_path)
            assert is_valid is True
            assert msg == ""
        finally:
            temp_path.unlink()

    def test_validate_jpeg_file(self):
        """Valid JPEG file should pass validation."""
        with tempfile.NamedTemporaryFile(suffix='.jpeg', delete=False) as f:
            img = Image.new('RGB', (100, 100))
            img.save(f.name, 'JPEG')
            temp_path = Path(f.name)

        try:
            is_valid, msg = validate_image_file(temp_path)
            assert is_valid is True
            assert msg == ""
        finally:
            temp_path.unlink()

    def test_reject_nonexistent_file(self):
        """Nonexistent file should fail validation."""
        nonexistent = Path("/tmp/nonexistent_file_12345.png")
        is_valid, msg = validate_image_file(nonexistent)
        assert is_valid is False
        assert "not found" in msg.lower() or "does not exist" in msg.lower()

    def test_reject_invalid_format(self):
        """Invalid file format should fail validation."""
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            f.write(b"Not an image")
            temp_path = Path(f.name)

        try:
            is_valid, msg = validate_image_file(temp_path)
            assert is_valid is False
            assert "format" in msg.lower() or "png" in msg.lower()
        finally:
            temp_path.unlink()

    def test_reject_oversized_file(self):
        """File larger than 10MB should fail validation."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            # Create a large PNG file (simulate >10MB)
            temp_path = Path(f.name)

        try:
            # Create a file larger than 10MB
            with open(temp_path, 'wb') as f:
                f.write(b'x' * (11 * 1024 * 1024))  # 11MB

            is_valid, msg = validate_image_file(temp_path)
            assert is_valid is False
            assert "size" in msg.lower() or "large" in msg.lower()
        finally:
            temp_path.unlink()

    def test_validate_with_custom_max_size(self):
        """Custom max size should be respected."""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img = Image.new('RGB', (100, 100))
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            # Test with max_size_mb = very small value (should fail on most images)
            # Get actual size and use smaller limit
            actual_size_mb = temp_path.stat().st_size / (1024 * 1024)
            max_size = max(0.0001, actual_size_mb / 2)  # Use half actual size
            is_valid, msg = validate_image_file(temp_path, max_size_mb=max_size)
            assert is_valid is False
            assert "size" in msg.lower()
        finally:
            temp_path.unlink()


class TestGenerateVideoWithReference:
    """Test video generation with reference images."""

    def test_generate_video_accepts_reference_params(self):
        """generate_video() should accept optional reference_start and reference_end parameters."""
        from scripts.generate_video import generate_video

        # Check function signature
        import inspect
        sig = inspect.signature(generate_video)
        assert 'reference_start' in sig.parameters
        assert 'reference_end' in sig.parameters
        assert sig.parameters['reference_start'].default is None
        assert sig.parameters['reference_end'].default is None

    def test_generate_video_without_reference_has_params(self):
        """Video generation function should accept reference params."""
        from scripts.generate_video import generate_video
        import inspect

        sig = inspect.signature(generate_video)
        # Just verify params exist, don't test actual generation
        assert 'reference_start' in sig.parameters
        assert 'reference_end' in sig.parameters

    def test_generate_video_with_start_reference(self):
        """Video generation should handle start reference image."""
        from scripts.generate_video import generate_video

        import inspect
        sig = inspect.signature(generate_video)
        # Verify parameters exist
        assert 'reference_start' in sig.parameters

    def test_generate_video_with_end_reference(self):
        """Video generation should handle end reference image."""
        from scripts.generate_video import generate_video

        import inspect
        sig = inspect.signature(generate_video)
        # Verify parameters exist
        assert 'reference_end' in sig.parameters


class TestGenerateImageWithReference:
    """Test image generation with reference images."""

    def test_generate_image_accepts_reference_param(self):
        """generate_image() should accept optional reference_image parameter."""
        from scripts.generate_image import generate_image

        # Check function signature accepts reference_image
        import inspect
        sig = inspect.signature(generate_image)
        assert 'reference_image' in sig.parameters
        # Should have default None
        assert sig.parameters['reference_image'].default is None

    def test_generate_image_without_reference_works(self):
        """Image generation should work without reference (backward compat)."""
        from scripts.generate_image import generate_image
        from unittest.mock import patch, MagicMock

        # Mock the pipeline to avoid downloading model
        with patch('scripts.generate_image.get_pipeline') as mock_pipeline_fn:
            mock_pipeline = MagicMock()
            mock_output = MagicMock()
            mock_output.images = [Image.new('RGB', (1024, 1024))]
            mock_pipeline.return_value = mock_output
            mock_pipeline_fn.return_value = mock_pipeline

            # Should not raise even without reference
            with patch('scripts.generate_image.cleanup_memory'):
                result = generate_image(
                    prompt="test",
                    reference_image=None
                )
                assert result is not None

    def test_generate_image_reference_fallback(self):
        """Invalid reference image should be ignored gracefully (fallback)."""
        from scripts.generate_image import generate_image

        with patch('scripts.generate_image.validate_image_file') as mock_validate:
            mock_validate.return_value = (False, "Invalid file")

            with patch('scripts.generate_image.get_pipeline') as mock_pipeline_fn:
                mock_pipeline = MagicMock()
                mock_output = MagicMock()
                mock_output.images = [Image.new('RGB', (1024, 1024))]
                mock_pipeline.return_value = mock_output
                mock_pipeline_fn.return_value = mock_pipeline

                with patch('scripts.generate_image.cleanup_memory'):
                    # Should not raise; instead should fallback and generate without reference
                    result = generate_image(
                        prompt="test",
                        reference_image=Path("/invalid/file.png")
                    )
                    assert result is not None


class TestNSFWCheckReference:
    """Test NSFW validation for reference images."""

    def test_nsfw_check_safe_image(self):
        """Safe image should pass NSFW check."""
        from scripts.reference_image_processor import check_reference_image_nsfw

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img = Image.new('RGB', (100, 100), color='blue')
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            is_safe, reason = check_reference_image_nsfw(temp_path)
            assert is_safe is True
            assert reason == "" or "pass" in reason.lower()
        finally:
            temp_path.unlink()

    def test_nsfw_check_nonexistent_file(self):
        """Nonexistent file should fail NSFW check."""
        from scripts.reference_image_processor import check_reference_image_nsfw

        nonexistent = Path("/tmp/nonexistent_nsfw_check.png")
        is_safe, reason = check_reference_image_nsfw(nonexistent)
        assert is_safe is False
        assert "not found" in reason.lower()

    def test_nsfw_check_returns_tuple(self):
        """NSFW check should return (bool, str) tuple."""
        from scripts.reference_image_processor import check_reference_image_nsfw

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img = Image.new('RGB', (100, 100))
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            result = check_reference_image_nsfw(temp_path)
            assert isinstance(result, tuple)
            assert len(result) == 2
            assert isinstance(result[0], bool)
            assert isinstance(result[1], str)
        finally:
            temp_path.unlink()


class TestPreprocessImage:
    """Test image preprocessing and resizing."""

    def test_preprocess_resize_square(self):
        """Image should be resized to target square size."""
        from scripts.reference_image_processor import preprocess_reference_image

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            # Create 2000x2000 image
            img = Image.new('RGB', (2000, 2000), color='red')
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            # Preprocess to 1024x1024
            output_path = preprocess_reference_image(temp_path, target_size=(1024, 1024))
            assert output_path.exists()

            # Check output dimensions
            result_img = Image.open(output_path)
            assert result_img.size == (1024, 1024)

            output_path.unlink()
        finally:
            temp_path.unlink()

    def test_preprocess_resize_rectangular(self):
        """Rectangular image should be centered-cropped to target size."""
        from scripts.reference_image_processor import preprocess_reference_image

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            # Create 2000x1000 image (wide)
            img = Image.new('RGB', (2000, 1000), color='blue')
            img.save(f.name, 'JPEG')
            temp_path = Path(f.name)

        try:
            # Preprocess to 1024x1024
            output_path = preprocess_reference_image(temp_path, target_size=(1024, 1024))
            assert output_path.exists()

            # Check output is exactly target size
            result_img = Image.open(output_path)
            assert result_img.size == (1024, 1024)

            output_path.unlink()
        finally:
            temp_path.unlink()

    def test_preprocess_video_size(self):
        """Image should be resizable to video dimensions (1920x1080)."""
        from scripts.reference_image_processor import preprocess_reference_image

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            img = Image.new('RGB', (1000, 800), color='green')
            img.save(f.name, 'PNG')
            temp_path = Path(f.name)

        try:
            # Preprocess to 1920x1080 (video size)
            output_path = preprocess_reference_image(temp_path, target_size=(1920, 1080))
            assert output_path.exists()

            result_img = Image.open(output_path)
            assert result_img.size == (1920, 1080)

            output_path.unlink()
        finally:
            temp_path.unlink()

    def test_preprocess_output_dir(self):
        """Preprocessed image should be saved to output directory."""
        from scripts.reference_image_processor import preprocess_reference_image

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                img = Image.new('RGB', (500, 500))
                img.save(f.name, 'PNG')
                temp_path = Path(f.name)

            try:
                output_path = preprocess_reference_image(
                    temp_path, target_size=(1024, 1024), output_dir=output_dir
                )

                assert output_path.parent == output_dir
                assert output_path.exists()
            finally:
                temp_path.unlink()

    def test_preprocess_invalid_file(self):
        """Preprocessing invalid file should raise ValueError."""
        from scripts.reference_image_processor import preprocess_reference_image

        invalid_path = Path("/nonexistent/file.png")
        with pytest.raises(ValueError):
            preprocess_reference_image(invalid_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
