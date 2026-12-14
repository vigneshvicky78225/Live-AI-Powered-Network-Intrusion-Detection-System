#!/usr/bin/env python3
"""
Cross-Platform AI-NIDS Server Launcher
======================================
Launches AI-NIDS in development (`run.py`) or WSGI (`gunicorn` on Linux/macOS,
`waitress` on Windows) mode using deployment profile defaults.
"""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.profiles import PROFILES, get_profile


def build_launch_command(
    mode: str = "wsgi",
    host: str = "127.0.0.1",
    port: int = 5000,
    workers: Optional[int] = None,
    threads: Optional[int] = None,
    profile_name: Optional[str] = None,
    platform_name: Optional[str] = None,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Build the server launch command for the target mode and platform."""
    profile = get_profile(profile_name)
    resolved_workers = int(workers if workers is not None else profile.workers)
    resolved_threads = int(threads if threads is not None else profile.threads)
    py = python_executable or sys.executable
    sys_platform = (platform_name or platform.system()).strip()

    if mode == "dev":
        return [py, "run.py", "--host", host, "--port", str(port)]

    if mode == "wsgi":
        if sys_platform.lower() == "windows":
            return [
                py,
                "-m",
                "waitress",
                "--host",
                host,
                "--port",
                str(port),
                "--threads",
                str(resolved_threads),
                "wsgi:application",
            ]
        return [
            py,
            "-m",
            "gunicorn",
            "--workers",
            str(resolved_workers),
            "--threads",
            str(resolved_threads),
            "--bind",
            f"{host}:{port}",
            "wsgi:application",
        ]

    raise ValueError(f"Unsupported mode '{mode}'. Expected 'dev' or 'wsgi'.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-platform AI-NIDS server launcher")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default=None,
        help="Deployment profile (sets AI_NIDS_PROFILE)",
    )
    parser.add_argument(
        "--mode",
        choices=["dev", "wsgi"],
        default="wsgi",
        help="Server mode (default: wsgi)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Bind port (default: 5000)")
    parser.add_argument("--workers", type=int, default=None, help="Override worker count")
    parser.add_argument("--threads", type=int, default=None, help="Override thread count")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without executing it",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    env = os.environ.copy()
    if args.profile is not None:
        env["AI_NIDS_PROFILE"] = args.profile

    cmd = build_launch_command(
        mode=args.mode,
        host=args.host,
        port=args.port,
        workers=args.workers,
        threads=args.threads,
        profile_name=args.profile,
    )

    if args.dry_run:
        active_profile = args.profile or env.get("AI_NIDS_PROFILE", "desktop")
        print(f"profile={active_profile} mode={args.mode} cmd={' '.join(cmd)}")
        return 0

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
