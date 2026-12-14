"""
Database Retention & Storage Utilities for AI-NIDS
==================================================
Provides safe, dry-run-first pruning of old NetworkFlow and resolved Alert
records, plus lightweight database storage statistics.
"""

from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Dict

from app import db
from app.models.database import Alert, NetworkFlow

logger = logging.getLogger(__name__)


def prune_old_records(
    retention_days: int = 30,
    dry_run: bool = True,
    include_resolved_alerts: bool = False,
) -> Dict[str, Any]:
    """
    Prune NetworkFlow rows (and optionally resolved Alert rows) older than retention_days.

    Args:
        retention_days: Minimum age in days for records to be pruned (must be >= 1).
        dry_run: When True, only counts matching rows without deleting.
        include_resolved_alerts: When True, also prunes resolved Alert rows older than cutoff.

    Returns:
        Dictionary with dry_run, retention_days, cutoff, matched counts, and deleted counts.
    """
    if not isinstance(retention_days, int) or isinstance(retention_days, bool) or retention_days < 1:
        raise ValueError("retention_days must be an integer >= 1")

    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=retention_days)

    flows_query = NetworkFlow.query.filter(NetworkFlow.timestamp < cutoff)
    flows_matched = int(flows_query.count())

    alerts_query = None
    alerts_matched = 0
    if include_resolved_alerts:
        alerts_query = Alert.query.filter(
            Alert.timestamp < cutoff,
            Alert.resolved.is_(True),
        )
        alerts_matched = int(alerts_query.count())

    if dry_run:
        return {
            'dry_run': True,
            'retention_days': retention_days,
            'cutoff': cutoff.isoformat(),
            'flows_matched': flows_matched,
            'alerts_matched': alerts_matched,
            'flows_deleted': 0,
            'alerts_deleted': 0,
        }

    flows_deleted = 0
    alerts_deleted = 0
    try:
        if flows_matched > 0:
            flows_deleted = int(flows_query.delete(synchronize_session=False))
        if include_resolved_alerts and alerts_query is not None and alerts_matched > 0:
            alerts_deleted = int(alerts_query.delete(synchronize_session=False))
        db.session.commit()
        logger.info(
            f"Pruned old records (retention_days={retention_days}): "
            f"flows_deleted={flows_deleted}, alerts_deleted={alerts_deleted}"
        )
    except Exception:
        db.session.rollback()
        logger.exception("Failed to prune old database records")
        raise

    return {
        'dry_run': False,
        'retention_days': retention_days,
        'cutoff': cutoff.isoformat(),
        'flows_matched': flows_matched,
        'alerts_matched': alerts_matched,
        'flows_deleted': flows_deleted,
        'alerts_deleted': alerts_deleted,
    }


def get_db_storage_stats() -> Dict[str, Any]:
    """Return database dialect, record counts, and file size (for file-backed SQLite)."""
    dialect = db.engine.dialect.name
    url_str = str(db.engine.url)
    flow_count = int(NetworkFlow.query.count())
    alert_count = int(Alert.query.count())

    db_size_bytes = None
    if dialect == 'sqlite' and ':memory:' not in url_str:
        db_path = db.engine.url.database
        if db_path and os.path.exists(db_path):
            db_size_bytes = int(os.path.getsize(db_path))

    return {
        'dialect': dialect,
        'flow_count': flow_count,
        'alert_count': alert_count,
        'db_size_bytes': db_size_bytes,
    }
