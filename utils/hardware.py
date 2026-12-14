"""
Hardware & Platform Inspection Utilities
========================================
Strictly informational, cross-platform hardware detection.
Never raises if OS-specific files (e.g., `/proc/meminfo`, `/proc/cpuinfo`) are absent.
"""

import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _parse_proc_meminfo(meminfo_path: Path) -> Dict[str, Optional[float]]:
    """Parse total and available RAM (in GB) from `/proc/meminfo` if readable."""
    total_gb: Optional[float] = None
    avail_gb: Optional[float] = None
    try:
        if meminfo_path.is_file():
            with open(meminfo_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        total_gb = round(kb / (1024 * 1024), 2)
                    elif line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        avail_gb = round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return {"total_ram_gb": total_gb, "available_ram_gb": avail_gb}


def _parse_proc_cpuinfo(cpuinfo_path: Path) -> Optional[str]:
    """Parse CPU model name from `/proc/cpuinfo` if readable."""
    try:
        if cpuinfo_path.is_file():
            with open(cpuinfo_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if ":" in line:
                        key, val = line.split(":", 1)
                        if key.strip().lower() in ("model name", "hardware", "processor", "model"):
                            cleaned = val.strip()
                            if cleaned:
                                return cleaned
    except Exception:
        pass
    return None


def get_hardware_info(
    meminfo_path: Optional[str] = "/proc/meminfo",
    cpuinfo_path: Optional[str] = "/proc/cpuinfo",
) -> Dict[str, Any]:
    """
    Collect informational host hardware & OS metadata safely.
    Never raises on missing `/proc` files or unsupported platforms.
    """
    sys_name = platform.system() or "Unknown"
    arch = (platform.machine() or "unknown").lower()
    is_arm64 = arch in ("aarch64", "arm64", "armv8l", "armv8b")
    is_windows = sys_name.lower() == "windows"
    is_linux = sys_name.lower() == "linux"

    mem = _parse_proc_meminfo(Path(meminfo_path)) if meminfo_path else {
        "total_ram_gb": None,
        "available_ram_gb": None,
    }
    cpu_model = _parse_proc_cpuinfo(Path(cpuinfo_path)) if cpuinfo_path else None
    if not cpu_model:
        cpu_model = platform.processor() or arch

    try:
        logical_cores = os.cpu_count() or 1
    except Exception:
        logical_cores = 1

    return {
        "os": sys_name,
        "os_release": platform.release() or "unknown",
        "architecture": arch,
        "cpu_model": cpu_model,
        "cpu_logical_cores": int(logical_cores),
        "total_ram_gb": mem["total_ram_gb"],
        "available_ram_gb": mem["available_ram_gb"],
        "python_version": sys.version.split()[0],
        "is_arm64": is_arm64,
        "is_windows": is_windows,
        "is_linux": is_linux,
    }
