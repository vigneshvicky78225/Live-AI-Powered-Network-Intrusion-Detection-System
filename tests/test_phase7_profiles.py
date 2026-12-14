"""
Phase 7 Stage 2 Deployment Profiles & Hardware Detection Tests
"""

from unittest.mock import patch
import pytest


class TestDeploymentProfiles:
    """1-4. Profile selection, defaults, validation, and env overrides."""

    @pytest.mark.parametrize(
        'profile_name,expected_xgb,expected_shap,expected_ae,expected_batch',
        [
            ('edge', 1, False, False, 100),
            ('desktop', 1, True, True, 500),
            ('server', 2, True, True, 500),
            ('high_performance', 4, True, True, 1000),
        ],
    )
    def test_all_four_profiles_via_env_and_arg(
        self,
        monkeypatch,
        profile_name,
        expected_xgb,
        expected_shap,
        expected_ae,
        expected_batch,
    ):
        from ml.inference.profiles import get_profile

        monkeypatch.setenv('AI_NIDS_PROFILE', profile_name)
        p_env = get_profile()
        p_arg = get_profile(profile_name)

        for p in (p_env, p_arg):
            assert p.name == profile_name
            assert p.xgb_threads == expected_xgb
            assert p.enable_shap is expected_shap
            assert p.load_autoencoder is expected_ae
            assert p.max_batch_size == expected_batch

    def test_default_profile_is_desktop_when_unset(self, monkeypatch):
        from ml.inference.profiles import get_profile

        monkeypatch.delenv('AI_NIDS_PROFILE', raising=False)
        profile = get_profile()
        assert profile.name == 'desktop'
        assert profile.enable_shap is True
        assert profile.load_autoencoder is True
        assert profile.max_batch_size == 500

    def test_invalid_profile_raises_value_error(self, monkeypatch):
        from ml.inference.profiles import get_profile

        monkeypatch.setenv('AI_NIDS_PROFILE', 'nonexistent_profile')
        with pytest.raises(ValueError):
            get_profile()

        with pytest.raises(ValueError):
            get_profile('invalid_tier')

    def test_explicit_env_overrides(self, monkeypatch):
        from ml.inference.profiles import get_profile

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        monkeypatch.setenv('AI_NIDS_ENABLE_SHAP', 'true')
        monkeypatch.setenv('AI_NIDS_XGB_THREADS', '3')
        monkeypatch.setenv('AI_NIDS_MAX_BATCH_SIZE', '250')
        monkeypatch.setenv('AI_NIDS_LOAD_AUTOENCODER', '1')

        profile = get_profile()
        assert profile.name == 'edge'
        assert profile.enable_shap is True
        assert profile.xgb_threads == 3
        assert profile.max_batch_size == 250
        assert profile.load_autoencoder is True


class TestHardwareDetection:
    """5. Cross-platform safe hardware info detection."""

    def test_get_hardware_info_handles_missing_proc_files(self):
        from utils.hardware import get_hardware_info

        with patch('builtins.open', side_effect=FileNotFoundError('/proc/meminfo missing')):
            info = get_hardware_info()

        assert isinstance(info, dict)
        for key in (
            'os',
            'os_release',
            'architecture',
            'cpu_model',
            'cpu_logical_cores',
            'total_ram_gb',
            'available_ram_gb',
            'python_version',
            'is_arm64',
            'is_windows',
            'is_linux',
        ):
            assert key in info


class TestAppProfileIntegration:
    """6. Flask create_app('testing') applies profile config and hardware info."""

    def test_create_app_applies_profile_config(self, monkeypatch):
        from app import create_app

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        app = create_app('testing')

        assert app.config['AI_NIDS_PROFILE'] == 'edge'
        assert app.config['MAX_DETECT_BATCH_SIZE'] == 100
        assert app.config['ENABLE_SHAP'] is False
        assert app.config['LOAD_AUTOENCODER'] is False
        assert isinstance(app.config['HARDWARE_INFO'], dict)
        assert app.config['TESTING'] is True
