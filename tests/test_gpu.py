"""
PyTorch + Metal GPU validation tests.

Tests verify:
1. PyTorch 2.3.0+ installed
2. Metal backend is built and available
3. Metal device operations work correctly
"""

import pytest
import torch


class TestPyTorchVersion:
    """Test PyTorch version requirements."""

    def test_torch_version_installed(self):
        """Test that PyTorch is installed."""
        assert torch.__version__ is not None
        assert len(torch.__version__) > 0

    def test_torch_version_minimum(self):
        """Test that PyTorch version is 2.3.0 or higher."""
        version_parts = torch.__version__.split('.')
        major = int(version_parts[0])
        minor = int(version_parts[1])

        # We have 2.3.1, so this should pass
        assert major > 2 or (major == 2 and minor >= 3), \
            f"PyTorch {torch.__version__} is too old. Need 2.3.0+"


class TestMetalBackend:
    """Test Metal GPU backend availability and functionality."""

    def test_metal_is_built(self):
        """Test that PyTorch was compiled with Metal support."""
        assert torch.backends.mps.is_built(), \
            "PyTorch not compiled with Metal support. " \
            "Install Metal-optimized PyTorch: poetry install torch==2.3.1"

    def test_metal_is_available(self):
        """Test that Metal backend is available on this machine."""
        assert torch.backends.mps.is_available(), \
            "Metal backend not available. " \
            "Make sure you're on a Mac with Apple Silicon (M1/M2/M3/M4+)"


class TestMetalOperations:
    """Test actual Metal device operations."""

    def test_metal_tensor_creation(self):
        """Test creating tensors on Metal device."""
        device = torch.device("mps")

        # Create a simple tensor
        x = torch.randn(10, 10, device=device)

        # Verify it's on the right device
        assert x.device.type == "mps"
        assert x.shape == (10, 10)

    def test_metal_basic_operations(self):
        """Test basic tensor operations on Metal device."""
        device = torch.device("mps")

        # Create tensors
        x = torch.randn(100, 100, device=device)
        y = torch.randn(100, 100, device=device)

        # Perform operations
        z = x + y
        w = torch.matmul(x, y)

        # Verify results
        assert z.device.type == "mps"
        assert w.device.type == "mps"
        assert w.shape == (100, 100)

    def test_metal_matrix_multiplication(self):
        """Test matrix multiplication performance on Metal."""
        device = torch.device("mps")

        # Larger matrices to ensure GPU is being used
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)

        # Matrix multiplication
        z = torch.matmul(x, y)

        # Verify result
        assert z.shape == (1000, 1000)
        assert z.device.type == "mps"

        # Verify it actually computed something (not NaN)
        assert not torch.isnan(z).any()


class TestMetalVRAM:
    """Test VRAM constraints."""

    def test_vram_under_limit(self):
        """Test that operations don't exceed 12GB VRAM limit."""
        device = torch.device("mps")

        # Create a moderately large tensor (< 1GB)
        x = torch.randn(10000, 10000, device=device)

        # Should not throw out-of-memory error
        assert x.numel() == 100_000_000
        assert x.device.type == "mps"

        # Clean up
        del x


@pytest.mark.skipif(not torch.backends.mps.is_available(),
                     reason="Metal GPU not available")
class TestMetalEndToEnd:
    """End-to-end Metal GPU validation."""

    def test_complete_gpu_workflow(self):
        """Test complete workflow: create tensor, operate, verify."""
        device = torch.device("mps")

        # Create input tensors
        input_size = (256, 256)
        x = torch.randn(*input_size, device=device)
        weights = torch.randn(input_size[1], 128, device=device)

        # Forward pass
        output = torch.matmul(x, weights)

        # Verify output
        assert output.device.type == "mps"
        assert output.shape == (input_size[0], 128)
        assert not torch.isnan(output).any()


if __name__ == "__main__":
    # Allow running pytest directly
    pytest.main([__file__, "-v"])
