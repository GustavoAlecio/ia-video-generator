#!/usr/bin/env python3
"""Batch processor for social media content generation - Phase 5."""

import csv
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.generate_image import generate_image
from scripts.generate_video import generate_video
from scripts.nsfw_validator import is_safe_prompt
from scripts.export_optimizer import optimize_for_platform

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def process_batch(csv_path: Path) -> Path:
    """Process batch of content generation from CSV.

    Args:
        csv_path: Path to CSV file with columns: prompt, tipo, duracao, plataforma

    Returns:
        Path to report CSV
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Create batch directory
    batch_dir = Path(__file__).parent.parent / "outputs" / "batches" / datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing batch: {csv_path}")
    logger.info(f"Output directory: {batch_dir}")

    # Read CSV
    rows = []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception as e:
        logger.error(f"Failed to read CSV: {e}")
        raise

    if not rows:
        logger.warning("CSV is empty")
        return batch_dir / "report.csv"

    # Validate columns
    required_cols = {"prompt", "tipo", "plataforma"}
    if not required_cols.issubset(set(rows[0].keys())):
        raise ValueError(f"CSV missing required columns. Need: {required_cols}")

    # Process each row
    results = []
    failed = []

    for i, row in enumerate(rows, 1):
        result = {
            "row": i,
            "prompt": row.get("prompt", "").strip(),
            "tipo": row.get("tipo", "").strip(),
            "plataforma": row.get("plataforma", "").strip(),
            "referencia_imagem": row.get("referencia_imagem", "").strip() or None,
            "referencia_video_inicio": row.get("referencia_video_inicio", "").strip() or None,
            "referencia_video_fim": row.get("referencia_video_fim", "").strip() or None,
            "status": "pending",
            "arquivo_original": "",
            "arquivo_instagram": "",
            "arquivo_tiktok": "",
            "tempo_gen": "",
        }

        logger.info(f"Processing row {i}/{len(rows)}: {result['prompt'][:50]}")

        # Validate
        if not result["prompt"]:
            result["status"] = "failed"
            result["arquivo_original"] = "Empty prompt"
            failed.append(result)
            continue

        if not is_safe_prompt(result["prompt"]):
            result["status"] = "failed"
            result["arquivo_original"] = "NSFW content"
            failed.append(result)
            continue

        if result["tipo"] not in ["imagem", "video"]:
            result["status"] = "failed"
            result["arquivo_original"] = f"Invalid tipo: {result['tipo']}"
            failed.append(result)
            continue

        if result["plataforma"] not in ["instagram", "tiktok"]:
            result["status"] = "failed"
            result["arquivo_original"] = f"Invalid plataforma: {result['plataforma']}"
            failed.append(result)
            continue

        # Generate content
        start_time = time.time()
        try:
            if result["tipo"] == "imagem":
                file_path = generate_image(
                    prompt=result["prompt"],
                    num_images=1,
                    seed=0,
                    width=1024,
                    height=1024,
                    num_inference_steps=25,
                    reference_image=Path(result["referencia_imagem"]) if result["referencia_imagem"] else None
                )
            else:  # video
                duration = int(row.get("duracao", "30"))
                if duration not in [15, 30, 60]:
                    raise ValueError(f"Invalid duration: {duration}")

                file_path = generate_video(
                    prompt=result["prompt"],
                    duration=duration,
                    format="vertical",
                    reference_start=Path(result["referencia_video_inicio"]) if result["referencia_video_inicio"] else None,
                    reference_end=Path(result["referencia_video_fim"]) if result["referencia_video_fim"] else None,
                )

            gen_time = time.time() - start_time
            result["tempo_gen"] = f"{gen_time:.1f}s"

            # Save original
            orig_dir = batch_dir / "original"
            orig_dir.mkdir(exist_ok=True)
            orig_file = orig_dir / file_path.name
            file_path.rename(orig_file)
            result["arquivo_original"] = str(orig_file.relative_to(batch_dir.parent.parent))

            # Export for platforms
            for platform in ["instagram", "tiktok"]:
                if platform == result["plataforma"] or True:  # Export for all platforms
                    try:
                        opt_file = optimize_for_platform(orig_file, platform)
                        platform_dir = batch_dir / platform
                        platform_dir.mkdir(exist_ok=True)

                        final_file = platform_dir / opt_file.name
                        opt_file.rename(final_file)

                        key = f"arquivo_{platform}"
                        result[key] = str(final_file.relative_to(batch_dir.parent.parent))
                    except Exception as e:
                        logger.warning(f"Export to {platform} failed: {e}")

            result["status"] = "success"
            results.append(result)

        except Exception as e:
            gen_time = time.time() - start_time
            result["tempo_gen"] = f"{gen_time:.1f}s"
            result["status"] = "failed"
            result["arquivo_original"] = str(e)[:100]
            failed.append(result)
            logger.error(f"Generation failed: {e}")

    # Write reports
    report_path = batch_dir / "report.csv"
    write_report(report_path, results)

    if failed:
        failed_path = batch_dir / "failed.csv"
        write_report(failed_path, failed)
        logger.warning(f"Failed items saved to: {failed_path}")

    # Cleanup old batches
    cleanup_old_batches()

    logger.info(f"Batch complete: {len(results)} succeeded, {len(failed)} failed")
    logger.info(f"Report: {report_path}")

    return report_path


def write_report(path: Path, rows: List[Dict]) -> None:
    """Write report CSV."""
    if not rows:
        return

    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Report written: {path}")


def cleanup_old_batches(days: int = 7) -> None:
    """Remove batches older than N days."""
    batches_dir = Path(__file__).parent.parent / "outputs" / "batches"
    if not batches_dir.exists():
        return

    cutoff = datetime.now() - timedelta(days=days)

    for batch_dir in batches_dir.iterdir():
        if not batch_dir.is_dir():
            continue

        try:
            batch_time = datetime.strptime(batch_dir.name, "%Y%m%d_%H%M%S")
            if batch_time < cutoff:
                import shutil
                shutil.rmtree(batch_dir)
                logger.info(f"Cleaned up old batch: {batch_dir.name}")
        except Exception as e:
            logger.debug(f"Cleanup error for {batch_dir.name}: {e}")


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("Usage: python scripts/batch_process.py <csv_file>")
        print("Example: python scripts/batch_process.py examples/batch_template.csv")
        return 1

    csv_path = Path(sys.argv[1])

    try:
        report_path = process_batch(csv_path)
        print(f"\n✅ Batch processing complete!")
        print(f"Report: {report_path}")
        return 0
    except Exception as e:
        print(f"\n❌ Batch processing failed: {e}")
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
