"""
Configurable Data Retention and Cleanup (Phase 8 — Stage 8.6)
=============================================================
Removes expired NetworkFlow and Alert records based on RETENTION_DAYS
and ALERT_RETENTION_DAYS without impacting recent live detections.
"""

from datetime import datetime, timedelta, timezone
import logging
from typing import Dict, Optional

from flask import current_app

from app import db
from app.models.database import Alert, NetworkFlow

logger = logging.getLogger(__name__)


def cleanup_expired_records(
    retention_days: Optional[int] = None,
    alert_retention_days: Optional[int] = None,
    include_unresolved_alerts: bool = False,
) -> Dict[str, int]:
    """
    Delete NetworkFlow and Alert rows older than the configured retention period.
    By default, only resolved alerts are purged unless `include_unresolved_alerts=True`.
    """
    flow_days = int(
        retention_days
        if retention_days is not None
        else current_app.config.get("RETENTION_DAYS", 30)
    )
    alert_days = int(
        alert_retention_days
        if alert_retention_days is not None
        else current_app.config.get("ALERT_RETENTION_DAYS", flow_days)
    )

    if flow_days < 0 or alert_days < 0:
        raise ValueError("Retention days must be >= 0")

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    flow_cutoff = now - timedelta(days=flow_days)
    alert_cutoff = now - timedelta(days=alert_days)

    try:
        flows_deleted = (
            NetworkFlow.query.filter(NetworkFlow.timestamp < flow_cutoff)
            .delete(synchronize_session=False)
        )
        alert_query = Alert.query.filter(Alert.timestamp < alert_cutoff)
        if not include_unresolved_alerts:
            alert_query = alert_query.filter(Alert.resolved.is_(True))
        alerts_deleted = alert_query.delete(synchronize_session=False)

        db.session.commit()
        logger.info(
            "Retention cleanup completed: flows_deleted=%d (days=%d), alerts_deleted=%d (days=%d)",
            flows_deleted,
            flow_days,
            alerts_deleted,
            alert_days,
        )
        return {
            "flows_deleted": int(flows_deleted or 0),
            "alerts_deleted": int(alerts_deleted or 0),
            "flow_retention_days": flow_days,
            "alert_retention_days": alert_days,
        }
    except Exception as exc:
        db.session.rollback()
        logger.error("Retention cleanup failed: %s", exc)
        raise
