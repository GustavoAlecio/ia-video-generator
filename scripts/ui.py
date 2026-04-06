#!/usr/bin/env python3
"""Gradio Web UI for Image and Video Generation - Phase 4.

Launch with: poetry run python scripts/ui.py
Access at: http://localhost:7860
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

import gradio as gr

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.generate_image import generate_image
from scripts.generate_video import generate_video
from scripts.nsfw_validator import is_safe_prompt
from scripts.ui_utils import (
    get_gpu_status,
    get_gpu_info,
    monitor_disk_space,
    get_history,
    format_file_size,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def validate_and_generate_image(prompt: str, format_choice: str, reference_file=None) -> tuple:
    """Generate image with validation.

    Args:
        prompt: Text description
        format_choice: "1024x1024" or "1920x1080"
        reference_file: Optional uploaded reference image file path

    Returns:
        Tuple of (image_path, status_message)
    """
    # Validate prompt
    if not prompt or len(prompt.strip()) == 0:
        return None, "❌ Please enter a prompt"

    if not is_safe_prompt(prompt):
        return None, "❌ Prompt contains inappropriate content. Please try another prompt."

    try:
        # Parse format
        width, height = map(int, format_choice.split("x"))

        # Generate image
        logger.info(f"Generating image: {prompt[:60]}...")
        image_path = generate_image(
            prompt=prompt,
            num_images=1,
            seed=0,
            width=width,
            height=height,
            num_inference_steps=25,
            reference_image=Path(reference_file) if reference_file else None
        )

        if image_path and image_path.exists():
            logger.info(f"✅ Image generated: {image_path}")
            return image_path, f"✅ Image generated successfully!"
        else:
            return None, "❌ Image generation failed - file not created"

    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        return None, f"❌ Error: {str(e)}"
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return None, f"❌ Generation failed: {str(e)}"


def validate_and_generate_video(prompt: str, duration: int, format_choice: str, reference_start_file=None, reference_end_file=None) -> tuple:
    """Generate video with validation.

    Args:
        prompt: Text description
        duration: 15, 30, or 60 seconds
        format_choice: "vertical" or "horizontal"
        reference_start_file: Optional uploaded reference image for start frame
        reference_end_file: Optional uploaded reference image for end frame

    Returns:
        Tuple of (video_path, status_message)
    """
    # Validate prompt
    if not prompt or len(prompt.strip()) == 0:
        return None, "❌ Please enter a prompt"

    if not is_safe_prompt(prompt):
        return None, "❌ Prompt contains inappropriate content. Please try another prompt."

    try:
        logger.info(f"Generating video: {prompt[:60]}... ({duration}s, {format_choice})")

        video_path = generate_video(
            prompt=prompt,
            duration=duration,
            format=format_choice,
            reference_start=Path(reference_start_file) if reference_start_file else None,
            reference_end=Path(reference_end_file) if reference_end_file else None,
        )

        if video_path and video_path.exists():
            logger.info(f"✅ Video generated: {video_path}")
            return video_path, f"✅ Video generated successfully! (Size: {format_file_size(video_path.stat().st_size)})"
        else:
            return None, "❌ Video generation failed - file not created"

    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        return None, f"❌ Error: {str(e)}"
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return None, f"❌ Generation failed: {str(e)}"


def update_history():
    """Get formatted history for display.

    Returns:
        Markdown-formatted history string
    """
    history = get_history()

    if not history:
        return "No generations yet. Generate your first image or video!"

    md = "### Recent Generations (Last 5)\n\n"
    for i, item in enumerate(history, 1):
        icon = "🖼️" if item["type"] == "image" else "🎬"
        md += f"{i}. {icon} **{item['type'].capitalize()}** - {item['timestamp']}\n"
        md += f"   Prompt: *{item['prompt']}*\n\n"

    return md


def update_stats():
    """Get formatted statistics.

    Returns:
        Markdown-formatted stats string
    """
    gpu_info = get_gpu_info()
    disk_stats = monitor_disk_space()

    stats = f"""
### System Status

**GPU:** {gpu_info}

**Disk Usage:**
- Total: {disk_stats['total_gb']} GB
- Images: {disk_stats['images_gb']} GB
- Videos: {disk_stats['videos_gb']} GB
- Usage: {disk_stats['percentage']:.1f}% of 16GB

⚠️ Note: Disk usage grows with each generation. Delete old files to free space.
"""

    return stats


# Create Gradio app
with gr.Blocks(
    title="IA Video & Image Generator",
) as app:
    gr.Markdown("# 🎬 IA Content Generator for Social Media")
    gr.Markdown("Generate stunning images and videos for Instagram, TikTok, YouTube using AI")

    with gr.Row():
        with gr.Column(scale=3):
            with gr.Tabs():
                # Tab 1: Image Generation
                with gr.Tab("🖼️ Generate Images"):
                    with gr.Column():
                        gr.Markdown("### Image Generation")
                        gr.Markdown("Create high-quality images optimized for social media")

                        img_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="E.g., 'sunset over mountains'",
                            lines=3
                        )

                        with gr.Row():
                            img_format = gr.Dropdown(
                                choices=["1024x1024", "1920x1080"],
                                value="1024x1024",
                                label="Resolution"
                            )

                        img_reference = gr.File(
                            label="Reference Image (optional)",
                            file_types=["image"],
                            file_count="single",
                        )

                        img_generate_btn = gr.Button("🎨 Generate Image", size="lg")
                        img_status = gr.Textbox(label="Status", interactive=False)
                        img_output = gr.Image(label="Generated Image", type="filepath")

                        img_generate_btn.click(
                            fn=validate_and_generate_image,
                            inputs=[img_prompt, img_format, img_reference],
                            outputs=[img_output, img_status]
                        )

                # Tab 2: Video Generation
                with gr.Tab("🎬 Generate Videos"):
                    with gr.Column():
                        gr.Markdown("### Video Generation")
                        gr.Markdown("Create 15-60 second videos with native audio (5-10 min generation time)")

                        vid_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="E.g., 'beautiful beach sunset waves'",
                            lines=3
                        )

                        with gr.Row():
                            vid_duration = gr.Dropdown(
                                choices=[5, 10, 15, 20, 30, 60],
                                value=30,
                                label="Duration (seconds)"
                            )
                            vid_format = gr.Dropdown(
                                choices=["vertical", "horizontal"],
                                value="vertical",
                                label="Format"
                            )

                        with gr.Row():
                            vid_reference_start = gr.File(
                                label="Reference Image - Start Frame (optional)",
                                file_types=["image"],
                                file_count="single",
                            )
                            vid_reference_end = gr.File(
                                label="Reference Image - End Frame (optional)",
                                file_types=["image"],
                                file_count="single",
                            )

                        vid_generate_btn = gr.Button("🎥 Generate Video", size="lg")
                        vid_status = gr.Textbox(label="Status", interactive=False)
                        vid_output = gr.Video(label="Generated Video")

                        vid_generate_btn.click(
                            fn=validate_and_generate_video,
                            inputs=[vid_prompt, vid_duration, vid_format, vid_reference_start, vid_reference_end],
                            outputs=[vid_output, vid_status]
                        )

        with gr.Column(scale=1):
            gr.Markdown("### 📊 System Status")

            stats_display = gr.Markdown(update_stats())

            gr.Markdown("### 📝 Recent Generations")

            history_display = gr.Markdown(update_history())

            refresh_btn = gr.Button("🔄 Refresh Stats", size="sm")
            refresh_btn.click(
                fn=update_stats,
                outputs=[stats_display]
            )

    gr.Markdown("""
---

### 💡 Tips
- **NSFW Validation:** Prompts with inappropriate content will be automatically rejected
- **Patience:** Video generation takes 5-10 minutes on Metal GPU. Loading bar will show progress
- **Formats:** Use vertical for TikTok/Instagram Reels, horizontal for YouTube Shorts
- **Download:** Right-click generated files to download or use browser download button
- **Durations:** 15s for short clips, 30s standard, 60s for longer content

### ⚠️ Warnings
- First generation downloads the model (~20GB) - this happens only once
- VRAM usage stays within 12GB limit with fp16 optimization
- Disk space grows with each generation - monitor in System Status above
""")


def launch_ui(share: bool = False, server_name: str = "127.0.0.1", server_port: int = 7860):
    """Launch the Gradio UI.

    Args:
        share: Whether to create a public sharing link
        server_name: Server address
        server_port: Server port
    """
    logger.info(f"Launching UI at http://{server_name}:{server_port}")
    app.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    logger.info("🚀 Starting IA Content Generator UI")
    logger.info(f"🖥️  GPU Available: {get_gpu_status()}")

    try:
        launch_ui()
    except Exception as e:
        logger.error(f"UI launch failed: {e}")
        raise
