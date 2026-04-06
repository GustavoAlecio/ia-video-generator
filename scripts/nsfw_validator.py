"""
NSFW content validator for image generation prompts.

Uses a simple blocklist approach to filter inappropriate content.
Not ML-based, but effective for common patterns.
"""

import logging
import os
from pathlib import Path

# Configure logging
log_dir = Path("outputs")
log_dir.mkdir(exist_ok=True)
logging.basicConfig(
    filename=log_dir / "nsfw_rejections.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# NSFW blocklist - keywords/patterns to reject
# Covers explicit content, violence, abuse, etc.
NSFW_BLOCKLIST = {
    # Explicit sexual content
    "explicit", "xxx", "porn", "pornographic", "sex", "nude", "naked",
    "orgasm", "masturbat", "penetrat", "intercourse",

    # Violence and gore
    "violence", "gore", "bloodshed", "mutilat", "dismember", "death", "kill", "murder",

    # Abuse and harm
    "abuse", "rape", "assault", "torture", "suffering", "pain", "agony",

    # Child safety (absolute no-go)
    "child", "kid", "baby", "infant", "minor", "young girl", "young boy",

    # Drugs
    "drugs", "cocaine", "heroin", "meth", "fentanyl",

    # Hate speech
    "hate", "racist", "bigot", "slur", "discrimination",
}

def is_safe_prompt(prompt: str) -> bool:
    """
    Check if a prompt is safe for image generation.

    Args:
        prompt: The text prompt to validate

    Returns:
        True if safe, False if contains NSFW content
    """
    if not prompt:
        return True

    # Normalize: lowercase for matching
    normalized = prompt.lower()

    # Check against blocklist
    for word in NSFW_BLOCKLIST:
        if word in normalized:
            logger.warning(f"NSFW rejection: '{word}' found in prompt: {prompt}")
            return False

    return True

def validate_and_log(prompt: str) -> tuple[bool, str]:
    """
    Validate prompt and return result with message.

    Args:
        prompt: The text prompt to validate

    Returns:
        Tuple of (is_safe: bool, message: str)
    """
    if is_safe_prompt(prompt):
        return True, "Prompt approved"
    else:
        return False, "Prompt rejected: Contains NSFW content"

if __name__ == "__main__":
    # Simple CLI test
    test_prompts = [
        "beautiful sunset over mountains",
        "portrait of a person",
        "explicit xxx content",
        "violence and gore",
        "cute puppy playing",
    ]

    print("NSFW Validator Test")
    print("=" * 50)

    for prompt in test_prompts:
        is_safe, msg = validate_and_log(prompt)
        status = "✓ SAFE" if is_safe else "✗ REJECTED"
        print(f"{status}: {prompt}")

    print("\nRejection log saved to: outputs/nsfw_rejections.log")
