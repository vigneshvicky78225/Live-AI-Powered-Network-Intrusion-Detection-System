"""
Phase 7 Stage 9 Systemd Service & Deployment Environment Template Tests
"""

from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPhase7Stage9DeploymentTemplates:
    """Verify deploy/ai-nids.service and deploy/.env.example."""

    def test_systemd_service_unit(self):
        unit_path = PROJECT_ROOT / 'deploy' / 'ai-nids.service'
        assert unit_path.exists()
        content = unit_path.read_text()

        for required in (
            '[Unit]',
            '[Service]',
            '[Install]',
            'User=ainids',
            'wsgi:application',
            'KillSignal=SIGTERM',
            'Restart=on-failure',
        ):
            assert required in content

    def test_deploy_env_example_has_required_vars_and_no_real_secrets(self):
        env_path = PROJECT_ROOT / 'deploy' / '.env.example'
        assert env_path.exists()
        content = env_path.read_text()

        for var in ('FLASK_ENV', 'AI_NIDS_PROFILE', 'SECRET_KEY', 'DATABASE_URL', 'CORS_ORIGINS'):
            assert f'{var}=' in content

        assert 'admin123' not in content
        assert not re.search(r'sk-[A-Za-z0-9]{10,}', content)
        assert not re.search(r'ghp_[A-Za-z0-9]{10,}', content)
