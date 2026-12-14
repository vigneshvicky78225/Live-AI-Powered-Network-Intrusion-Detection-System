"""
Phase 7 Stage 7 Edge Requirements & Cross-Platform Server Launcher Tests
"""

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPhase7Stage7EdgeAndLauncher:
    """Verify requirements-edge.txt and scripts/start_server.py."""

    def test_requirements_edge_excludes_heavy_deps_and_splits_wsgi(self):
        req_path = PROJECT_ROOT / 'requirements-edge.txt'
        assert req_path.exists()

        lines = [
            line.strip()
            for line in req_path.read_text().splitlines()
            if line.strip() and not line.strip().startswith('#')
        ]
        pkg_names = [line.split('==')[0].split('>=')[0].split(';')[0].strip().lower() for line in lines]

        for excluded in ('torch', 'matplotlib', 'torch-geometric', 'transformers'):
            assert excluded not in pkg_names

        joined = '\n'.join(lines)
        assert 'gunicorn' in joined and 'platform_system != "Windows"' in joined
        assert 'waitress' in joined and 'platform_system == "Windows"' in joined

    def test_build_launch_command_linux_windows_and_dev(self):
        from scripts.start_server import build_launch_command

        cmd_edge = build_launch_command(
            profile_name='edge', mode='wsgi', host='127.0.0.1', port=5000, platform_name='Linux'
        )
        assert 'gunicorn' in cmd_edge
        assert '--workers' in cmd_edge and cmd_edge[cmd_edge.index('--workers') + 1] == '1'
        assert '--threads' in cmd_edge and cmd_edge[cmd_edge.index('--threads') + 1] == '2'
        assert 'wsgi:application' in cmd_edge

        cmd_srv = build_launch_command(
            profile_name='server', mode='wsgi', host='0.0.0.0', port=8000, platform_name='Linux'
        )
        assert 'gunicorn' in cmd_srv
        assert '--workers' in cmd_srv and cmd_srv[cmd_srv.index('--workers') + 1] == '1'
        assert '--threads' in cmd_srv and cmd_srv[cmd_srv.index('--threads') + 1] == '4'
        assert '0.0.0.0:8000' in cmd_srv

        cmd_win = build_launch_command(
            profile_name='edge', mode='wsgi', host='127.0.0.1', port=5000, platform_name='Windows'
        )
        assert 'waitress' in cmd_win
        assert '--threads' in cmd_win and cmd_win[cmd_win.index('--threads') + 1] == '2'
        assert 'wsgi:application' in cmd_win

        cmd_dev = build_launch_command(
            profile_name='edge', mode='dev', host='127.0.0.1', port=5000, platform_name='Linux'
        )
        assert 'run.py' in cmd_dev

    def test_start_server_dry_run_subprocess(self):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / 'scripts' / 'start_server.py'), '--profile', 'edge', '--mode', 'wsgi', '--dry-run'],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert 'gunicorn' in proc.stdout or 'waitress' in proc.stdout
        assert 'wsgi:application' in proc.stdout
