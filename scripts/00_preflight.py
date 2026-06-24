#!/usr/bin/env python3
import platform
import subprocess
import sys

def check_system():
    print("=== Preflight Checks ===")
    
    # 1. OS & Architecture
    if platform.system() != "Darwin":
        print("❌ Error: Must be running on macOS.")
        sys.exit(1)
    if platform.machine() != "arm64":
        print("❌ Error: Must be running on Apple Silicon (arm64).")
        sys.exit(1)
    print("✅ Apple Silicon (arm64) macOS detected.")

    # 2. Python Version
    if sys.version_info.major != 3 or sys.version_info.minor != 12:
        print(f"❌ Error: Python 3.12 is required. Found {sys.version_info.major}.{sys.version_info.minor}")
        sys.exit(1)
    print("✅ Python 3.12 detected.")

    # 3. Xcode Command Line Tools
    try:
        subprocess.run(["xcode-select", "-p"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("✅ Xcode Command Line Tools installed.")
    except subprocess.CalledProcessError:
        print("❌ Error: Xcode Command Line Tools not found. Run: xcode-select --install")
        sys.exit(1)

    # 4. Unified Memory Check
    try:
        memsize_str = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()
        memsize_gb = int(memsize_str) / (1024 ** 3)
        if memsize_gb < 36:
            print(f"⚠️ Warning: Found {memsize_gb:.1f}GB memory. The target is 36GB for Qwen3-14B FP16 + OS overhead.")
        else:
            print(f"✅ Found {memsize_gb:.1f}GB unified memory.")
    except Exception as e:
        print(f"❌ Error checking memory: {e}")
        sys.exit(1)

    # 5. Wired Memory Limit Check (important for MLX/Metal memory allocation)
    try:
        wired_limit = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"]).strip()
        wired_limit_gb = int(wired_limit) / 1024
        print(f"ℹ️ Current iogpu.wired_limit_mb: {wired_limit_gb:.1f}GB")
        if wired_limit_gb < 28:
            print("⚠️ WARNING: GPU wired memory limit is low. To avoid OOM when loading large models:")
            print("   sudo sysctl iogpu.wired_limit_mb=30000")
            print("   (Leave ~6GB for the OS to prevent starvation)")
        else:
            print("✅ GPU wired memory limit looks good.")
    except Exception:
        print("⚠️ Could not check iogpu.wired_limit_mb. This is normal on older macOS, but keep it in mind.")

    # 6. Hardware Fit Report
    print("\n=== Hardware / Fit Report ===")
    print("Model: Qwen/Qwen3-14B")
    print(" - FP16 Size: ~28GB")
    print(" - 4-bit Size: ~8-9GB")
    print("\nSince you have 36GB of unified memory:")
    print(" - FP16 fits, but leaves limited headroom for KV cache / OS.")
    print(" - 4-bit fits easily and allows high concurrency benchmarking.")
    print(" - Stretch MoE (Qwen3-30B-A3B) in 4-bit is ~18GB, which will also fit!")
    print("\nAll preflight checks passed. You are ready to proceed to Quantization.\n")

if __name__ == "__main__":
    check_system()
