#!/usr/bin/env python3
"""
Validate PyTorch + NVIDIA CUDA GPU setup on Windows.

This script checks:
1. PyTorch version (2.3.0+)
2. CUDA availability
3. NVIDIA GPU device creation and operations
4. VRAM usage (should not exceed 8GB for RTX 3070)
"""

import sys
import subprocess

try:
    import torch
except ImportError as e:
    print("❌ ERROR: PyTorch not installed!")
    print(f"   {e}")
    print("\n   Run: poetry install")
    sys.exit(1)

def get_gpu_info():
    """Get NVIDIA GPU info using nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout.strip()
    except Exception:
        return None

def main():
    print("\n" + "="*60)
    print("PyTorch + NVIDIA CUDA GPU Validation")
    print("="*60 + "\n")

    # 1. Check PyTorch version
    print(f"📦 PyTorch version: {torch.__version__}")
    version_parts = torch.__version__.split('.')
    try:
        major = int(version_parts[0])
        minor = int(version_parts[1])
        if major < 2 or (major == 2 and minor < 3):
            print("   ⚠️  WARNING: Recommended version is 2.3.0+")
    except (ValueError, IndexError):
        pass

    # 2. Check CUDA availability
    print(f"\n🔧 CUDA built: {torch.cuda.is_built()}")
    if not torch.cuda.is_built():
        print("   ❌ ERROR: PyTorch not compiled with CUDA support!")
        print("   Install CUDA-enabled PyTorch:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)

    print(f"🔧 CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("   ❌ ERROR: CUDA not available!")
        print("   Make sure you have:")
        print("   • NVIDIA GPU (RTX 3070 or better)")
        print("   • NVIDIA CUDA Toolkit 12.1+ installed")
        print("   • NVIDIA Driver 530+ installed")
        sys.exit(1)

    # 3. Get GPU info
    print(f"\n📊 GPU Device Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"\n   Device {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"   • Total Memory: {props.total_memory / 1024 / 1024 / 1024:.1f}GB")
        print(f"   • CUDA Capability: {props.major}.{props.minor}")

    # Get info from nvidia-smi
    gpu_info = get_gpu_info()
    if gpu_info:
        print(f"\n   nvidia-smi: {gpu_info}")

    # 4. Test tensor creation on GPU
    print("\n🧪 Testing CUDA device operations...")
    try:
        # Create a simple tensor on GPU
        device = torch.device("cuda")
        print(f"   Device: {device}")

        # Create and operate on tensor
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        z = torch.matmul(x, y)

        print(f"   ✓ Tensor creation: OK")
        print(f"   ✓ Matrix multiplication: OK")
        print(f"   ✓ Result shape: {z.shape}")
    except Exception as e:
        print(f"   ❌ ERROR during CUDA operations: {e}")
        sys.exit(1)

    # 5. Check device properties and memory
    print("\n📊 CUDA Device Properties:")
    try:
        allocated = torch.cuda.memory_allocated() / 1024 / 1024  # MB
        reserved = torch.cuda.memory_reserved() / 1024 / 1024  # MB
        print(f"   Memory allocated: {allocated:.1f} MB")
        print(f"   Memory reserved: {reserved:.1f} MB")

        # For RTX 3070 (8GB), warn if over 7GB
        if allocated > 7 * 1024:
            print(f"   ⚠️  WARNING: Using more than 7GB VRAM!")
    except Exception as e:
        print(f"   Could not get device memory stats: {e}")

    # 6. Success
    print("\n" + "="*60)
    print("✅ NVIDIA CUDA GPU validation PASSED!")
    print("="*60 + "\n")
    print("Your setup is ready for:")
    print("  • Phase 2: Image generation (Stable Diffusion 3.5)")
    print("  • Phase 3: Video generation (LTX-2)")
    print("\n")

if __name__ == "__main__":
    main()
