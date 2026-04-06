"""Tests for Gradio web UI interface (Phase 4)."""

import sys
from pathlib import Path
import pytest

# Add scripts directory to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import UI utilities
from scripts.ui_utils import (
    get_gpu_status,
    get_gpu_info,
    monitor_disk_space,
    get_history,
    format_file_size,
)


class TestUIUtilities:
    """Test UI utility functions."""

    def test_gpu_status_returns_bool(self):
        """GPU status should return boolean."""
        status = get_gpu_status()
        assert isinstance(status, bool)

    def test_gpu_info_returns_string(self):
        """GPU info should return string."""
        info = get_gpu_info()
        assert isinstance(info, str)
        assert "GPU" in info

    def test_disk_space_monitoring(self):
        """Disk space monitoring should return dict with metrics."""
        stats = monitor_disk_space()

        assert isinstance(stats, dict)
        assert "total_gb" in stats
        assert "images_gb" in stats
        assert "videos_gb" in stats
        assert "percentage" in stats

        # All should be non-negative
        assert stats["total_gb"] >= 0
        assert stats["images_gb"] >= 0
        assert stats["videos_gb"] >= 0
        assert stats["percentage"] >= 0

    def test_format_file_size(self):
        """File size formatting should work correctly."""
        assert "B" in format_file_size(512)
        assert "KB" in format_file_size(1024 * 10)
        assert "MB" in format_file_size(1024 * 1024 * 5)
        assert "GB" in format_file_size(1024 * 1024 * 1024 * 2)

    def test_get_history_returns_list(self):
        """History should return list of generations."""
        history = get_history()
        assert isinstance(history, list)
        assert len(history) <= 5

        # If there are items, verify structure
        for item in history:
            assert "type" in item
            assert "path" in item
            assert "prompt" in item
            assert "timestamp" in item
            assert item["type"] in ["image", "video"]


class TestUIModuleImports:
    """Test UI module can be imported."""

    def test_ui_module_imports(self):
        """UI module should be importable after implementation."""
        try:
            from scripts import ui
            assert hasattr(ui, 'launch_ui'), "ui module should have launch_ui function"
        except ImportError:
            pytest.skip("UI module not yet implemented (task #35)")


class TestUIApp:
    """Test Gradio app functionality."""

    def test_gradio_app_initialization(self):
        """Gradio app should initialize without errors."""
        try:
            from scripts.ui import app
            assert app is not None, "app should not be None"
        except ImportError:
            pytest.skip("UI module not yet implemented (task #35)")
        except Exception as e:
            pytest.fail(f"App initialization failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
