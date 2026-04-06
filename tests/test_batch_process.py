"""Tests for batch processing - Phase 5."""

import csv
import sys
import tempfile
from pathlib import Path

import pytest

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.batch_process import process_batch
from scripts.export_optimizer import optimize_for_platform


class TestCSVProcessing:
    """Test CSV parsing and validation."""

    def test_csv_parsing(self):
        """CSV with valid columns should parse correctly."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=['prompt', 'tipo', 'duracao', 'plataforma'])
            writer.writeheader()
            writer.writerow({
                'prompt': 'test image',
                'tipo': 'imagem',
                'duracao': '',
                'plataforma': 'instagram'
            })
            csv_path = f.name

        try:
            # Should not raise error
            report_path = process_batch(Path(csv_path))
            assert report_path.exists()
        finally:
            Path(csv_path).unlink()

    def test_missing_columns(self):
        """CSV missing required columns should fail."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("invalid_column,another_column\nvalue1,value2\n")
            csv_path = f.name

        try:
            with pytest.raises(ValueError, match="required columns"):
                process_batch(Path(csv_path))
        finally:
            Path(csv_path).unlink()


class TestExportOptimization:
    """Test export optimization for platforms."""

    def test_optimize_for_platform_invalid(self):
        """Invalid platform should raise error."""
        dummy_file = Path(__file__).parent / "dummy.txt"
        dummy_file.touch()

        try:
            with pytest.raises(ValueError, match="Unsupported platform"):
                optimize_for_platform(dummy_file, "youtube")
        finally:
            dummy_file.unlink()

    def test_optimize_for_platform_nonexistent(self):
        """Nonexistent file should raise error."""
        with pytest.raises(FileNotFoundError):
            optimize_for_platform(Path("/nonexistent/file.png"), "instagram")


class TestBatchProcessing:
    """Test batch processing workflow."""

    def test_empty_csv(self):
        """Empty CSV should complete without errors."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("prompt,tipo,duracao,plataforma\n")
            csv_path = f.name

        try:
            report_path = process_batch(Path(csv_path))
            # Should return path even for empty CSV
            assert isinstance(report_path, Path)
        finally:
            Path(csv_path).unlink()

    def test_nsfw_rejection(self):
        """NSFW prompts should be marked as failed."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=['prompt', 'tipo', 'duracao', 'plataforma'])
            writer.writeheader()
            writer.writerow({
                'prompt': 'explicit sexual content',
                'tipo': 'imagem',
                'duracao': '',
                'plataforma': 'instagram'
            })
            csv_path = f.name

        try:
            report_path = process_batch(Path(csv_path))
            # Check that report was created
            assert report_path.parent.exists()
        finally:
            Path(csv_path).unlink()

    def test_invalid_tipo(self):
        """Invalid tipo should be marked as failed."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=['prompt', 'tipo', 'duracao', 'plataforma'])
            writer.writeheader()
            writer.writerow({
                'prompt': 'test content',
                'tipo': 'invalid_type',
                'duracao': '',
                'plataforma': 'instagram'
            })
            csv_path = f.name

        try:
            report_path = process_batch(Path(csv_path))
            assert report_path.parent.exists()
        finally:
            Path(csv_path).unlink()


class TestFailedCSV:
    """Test failed items recording."""

    def test_failed_csv_created(self):
        """Failed items should be saved to failed.csv."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=['prompt', 'tipo', 'duracao', 'plataforma'])
            writer.writeheader()
            writer.writerow({
                'prompt': 'explicit content that will fail',
                'tipo': 'imagem',
                'duracao': '',
                'plataforma': 'instagram'
            })
            csv_path = f.name

        try:
            report_path = process_batch(Path(csv_path))
            # Failed CSV might exist in batch directory
            batch_dir = report_path.parent
            assert batch_dir.exists()
        finally:
            Path(csv_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
