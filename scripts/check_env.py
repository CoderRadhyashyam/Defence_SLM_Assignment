"""Phase 1: Check Python environment and local hardware specs on Windows."""

import ctypes
import os
import platform
import shutil
import subprocess
import sys


class MemoryStatus(ctypes.Structure):
    """Windows structure used to query total and available RAM."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) on Windows."""
    mem = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    gb = 1024 ** 3
    return mem.ullTotalPhys / gb, mem.ullAvailPhys / gb


def get_gpu_info() -> str:
    """Query NVIDIA GPU name, VRAM, and driver version via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or "No NVIDIA GPU output."
    except (FileNotFoundError, subprocess.SubprocessError):
        return "No NVIDIA GPU detected (or nvidia-smi not available)."


def main() -> None:
    """Print Python, CPU, RAM, GPU, and disk space details."""
    in_venv = sys.prefix != sys.base_prefix
    total_ram, avail_ram = get_ram_gb()

    print("=== Phase 1: Environment & Hardware Check ===")
    print(f"Python Version : {sys.version.split()[0]}")
    print(f"Python Path    : {sys.executable}")
    print(f"In Virtual Env : {in_venv}")
    print(f"OS / Arch      : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"CPU Cores      : {os.cpu_count()} logical processors")
    print(f"System RAM     : {total_ram:.2f} GB total | {avail_ram:.2f} GB currently free")
    print(f"GPU            : {get_gpu_info()}")

    for drive in ("C:\\", "D:\\"):
        if os.path.exists(drive):
            usage = shutil.disk_usage(drive)
            free_gb = usage.free / (1024 ** 3)
            total_gb = usage.total / (1024 ** 3)
            print(f"Disk {drive}      : {free_gb:.2f} GB free / {total_gb:.2f} GB total")


if __name__ == "__main__":
    main()
