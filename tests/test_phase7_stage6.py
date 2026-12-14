"""
Phase 7 Stage 6 SQLite WAL, PostgreSQL Pooling Config & Retention Pruning Tests
"""

from datetime import datetime, timedelta, timezone
from flask import Flask
from sqlalchemy import text


class TestPhase7Stage6DatabaseAndRetention:
    """Verify SQLite WAL pragmas, PG pool config, and retention pruning."""

    def test_file_backed_sqlite_enables_wal_and_busy_timeout(self, tmp_path, monkeypatch):
        from app import create_app
        from app.models.database import db

        db_file = tmp_path / 'wal_test.db'
        monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_file}')
        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')

        app = create_app('default')
        with app.app_context():
            mode = db.session.execute(text('PRAGMA journal_mode')).scalar()
            timeout = db.session.execute(text('PRAGMA busy_timeout')).scalar()
            assert str(mode).lower() == 'wal'
            assert int(timeout) == 5000
            db.session.remove()
            db.engine.dispose()

    def test_testing_config_in_memory_sqlite_works(self, monkeypatch):
        from app import create_app
        from app.models.database import db

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        app = create_app('testing')
        assert app.config['TESTING'] is True
        assert 'sqlite:///:memory:' in app.config['SQLALCHEMY_DATABASE_URI']
        with app.app_context():
            db.create_all()
            assert db.session.execute(text('SELECT 1')).scalar() == 1
            db.session.remove()
            db.drop_all()

    def test_postgresql_uri_populates_engine_pool_options(self):
        from config import apply_profile_to_config

        app = Flask(__name__)
        app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://user:pass@localhost:5432/nids'
        apply_profile_to_config(app, profile_name='server')

        opts = app.config.get('SQLALCHEMY_ENGINE_OPTIONS', {})
        assert opts.get('pool_pre_ping') is True
        assert opts.get('pool_size') == 5
        assert opts.get('max_overflow') == 10

    def test_prune_old_records_dry_run_and_execute(self, monkeypatch):
        from app import create_app
        from app.models.database import Alert, NetworkFlow, db
        from utils.retention import prune_old_records

        monkeypatch.setenv('AI_NIDS_PROFILE', 'edge')
        app = create_app('testing')
        with app.app_context():
            db.create_all()
            now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
            old_ts = now_naive - timedelta(days=45)
            recent_ts = now_naive - timedelta(days=2)

            db.session.add_all([
                NetworkFlow(source_ip='10.0.0.1', destination_ip='10.0.0.2', timestamp=old_ts),
                NetworkFlow(source_ip='10.0.0.3', destination_ip='10.0.0.4', timestamp=recent_ts),
                Alert(attack_type='DDoS', severity='high', confidence=0.9, timestamp=old_ts, resolved=True),
                Alert(attack_type='Bot', severity='high', confidence=0.9, timestamp=recent_ts, resolved=False),
            ])
            db.session.commit()

            dry = prune_old_records(retention_days=30, dry_run=True, include_resolved_alerts=True)
            assert dry['dry_run'] is True
            assert dry['flows_matched'] == 1
            assert dry['alerts_matched'] == 1
            assert dry['flows_deleted'] == 0
            assert dry['alerts_deleted'] == 0
            assert NetworkFlow.query.count() == 2
            assert Alert.query.count() == 2

            exe = prune_old_records(retention_days=30, dry_run=False, include_resolved_alerts=True)
            assert exe['dry_run'] is False
            assert exe['flows_deleted'] == 1
            assert exe['alerts_deleted'] == 1
            assert NetworkFlow.query.count() == 1
            assert Alert.query.count() == 1

            db.session.remove()
            db.drop_all()
