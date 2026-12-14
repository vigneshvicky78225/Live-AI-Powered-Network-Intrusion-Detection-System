"""
Idempotent Database Schema Migration Runner (Phase 8 — Stage 8.6)
==================================================================
Safely upgrades existing SQLite / PostgreSQL databases with live-flow metadata
columns and indexes without destroying existing rows or requiring Flask-Migrate.
"""

from datetime import datetime, timezone
import logging
from typing import Dict, List, Tuple

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

MIGRATION_ID_STAGE86 = "20261213_01_live_flow_metadata"

# (column_name, sql_type_sqlite, sql_type_generic)
NETWORK_FLOW_NEW_COLUMNS: List[Tuple[str, str, str]] = [
    ("flow_id", "VARCHAR(64)", "VARCHAR(64)"),
    ("binary_prediction", "VARCHAR(20)", "VARCHAR(20)"),
    ("confidence", "FLOAT", "DOUBLE PRECISION"),
    ("anomaly_score", "FLOAT", "DOUBLE PRECISION"),
    ("explanation_metadata", "TEXT", "TEXT"),
    ("collector_source", "VARCHAR(64)", "VARCHAR(64)"),
    ("processing_status", "VARCHAR(20) DEFAULT 'processed'", "VARCHAR(20) DEFAULT 'processed'"),
    ("error_message", "TEXT", "TEXT"),
    ("flow_dedup_hash", "VARCHAR(64)", "VARCHAR(64)"),
]

ALERT_NEW_COLUMNS: List[Tuple[str, str, str]] = [
    ("flow_id", "VARCHAR(64)", "VARCHAR(64)"),
    ("collector_source", "VARCHAR(64)", "VARCHAR(64)"),
    ("binary_prediction", "VARCHAR(20)", "VARCHAR(20)"),
    ("anomaly_score", "FLOAT", "DOUBLE PRECISION"),
    ("flow_duration", "FLOAT", "DOUBLE PRECISION"),
    ("packets_total", "INTEGER", "INTEGER"),
    ("bytes_total", "BIGINT", "BIGINT"),
    ("processing_status", "VARCHAR(20) DEFAULT 'processed'", "VARCHAR(20) DEFAULT 'processed'"),
    ("flow_dedup_hash", "VARCHAR(64)", "VARCHAR(64)"),
]

INDEX_DEFINITIONS: List[Tuple[str, str, str]] = [
    ("idx_nf_flow_id", "network_flows", "flow_id"),
    ("idx_nf_collector_source", "network_flows", "collector_source"),
    ("idx_nf_processing_status", "network_flows", "processing_status"),
    ("idx_nf_dedup_hash", "network_flows", "flow_dedup_hash"),
    ("idx_alert_flow_id", "alerts", "flow_id"),
    ("idx_alert_collector_source", "alerts", "collector_source"),
    ("idx_alert_dedup_hash", "alerts", "flow_dedup_hash"),
]


def _ensure_migrations_table(conn) -> None:
    conn.execute(
        text(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version VARCHAR(64) PRIMARY KEY,
                applied_at VARCHAR(64) NOT NULL
            )
            """
        )
    )


def _add_missing_columns(
    conn,
    inspector,
    table_name: str,
    columns_spec: List[Tuple[str, str, str]],
    dialect_name: str,
) -> List[str]:
    existing_tables = set(inspector.get_table_names())
    if table_name not in existing_tables:
        return []
    existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
    added: List[str] = []
    for col_name, sqlite_type, generic_type in columns_spec:
        if col_name not in existing_cols:
            col_type = sqlite_type if dialect_name == "sqlite" else generic_type
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}"))
            added.append(f"{table_name}.{col_name}")
    return added


def run_schema_migrations(engine: Engine) -> Dict[str, object]:
    """
    Apply all idempotent schema migrations to `engine`.
    Returns summary dict with applied columns, indexes, and recorded version.
    """
    dialect_name = engine.dialect.name
    added_columns: List[str] = []
    created_indexes: List[str] = []

    with engine.begin() as conn:
        _ensure_migrations_table(conn)
        inspector = inspect(conn)

        added_columns.extend(
            _add_missing_columns(conn, inspector, "network_flows", NETWORK_FLOW_NEW_COLUMNS, dialect_name)
        )
        added_columns.extend(
            _add_missing_columns(conn, inspector, "alerts", ALERT_NEW_COLUMNS, dialect_name)
        )

        # Refresh inspector after ALTER TABLE calls
        inspector = inspect(conn)
        existing_tables = set(inspector.get_table_names())
        for idx_name, tbl_name, col_name in INDEX_DEFINITIONS:
            if tbl_name not in existing_tables:
                continue
            existing_idxs = {i["name"] for i in inspector.get_indexes(tbl_name)}
            if idx_name not in existing_idxs:
                conn.execute(
                    text(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {tbl_name} ({col_name})")
                )
                created_indexes.append(idx_name)

        already = conn.execute(
            text("SELECT version FROM schema_migrations WHERE version = :v"),
            {"v": MIGRATION_ID_STAGE86},
        ).fetchone()
        if not already:
            conn.execute(
                text("INSERT INTO schema_migrations (version, applied_at) VALUES (:v, :ts)"),
                {"v": MIGRATION_ID_STAGE86, "ts": datetime.now(timezone.utc).isoformat()},
            )

    if added_columns or created_indexes:
        logger.info(
            "Applied schema migration %s: added_columns=%s, created_indexes=%s",
            MIGRATION_ID_STAGE86,
            added_columns,
            created_indexes,
        )
    return {
        "version": MIGRATION_ID_STAGE86,
        "added_columns": added_columns,
        "created_indexes": created_indexes,
    }
