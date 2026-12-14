"""
Deployment Profiles for AI-NIDS
===============================
Defines resource-bounded runtime profiles (`edge`, `desktop`, `server`,
`high_performance`) with explicit environment variable overrides.
"""

import os
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DeploymentProfile:
    """Immutable deployment profile controlling threads, memory, and SHAP behavior."""

    name: str
    xgb_threads: int
    torch_threads: int
    enable_shap: bool
    shap_lazy: bool
    load_autoencoder: bool
    max_batch_size: int
    workers: int
    threads: int
    sqlite_wal: bool
    log_level: str
    inference_runtime: str = "xgboost"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize profile to a plain dictionary."""
        return asdict(self)


PROFILES: Dict[str, DeploymentProfile] = {
    "edge": DeploymentProfile(
        name="edge",
        xgb_threads=1,
        torch_threads=1,
        enable_shap=False,
        shap_lazy=True,
        load_autoencoder=False,
        max_batch_size=100,
        workers=1,
        threads=2,
        sqlite_wal=True,
        log_level="WARNING",
        inference_runtime="xgboost",
    ),
    "desktop": DeploymentProfile(
        name="desktop",
        xgb_threads=1,
        torch_threads=2,
        enable_shap=True,
        shap_lazy=True,
        load_autoencoder=True,
        max_batch_size=500,
        workers=1,
        threads=4,
        sqlite_wal=True,
        log_level="INFO",
        inference_runtime="xgboost",
    ),
    "server": DeploymentProfile(
        name="server",
        xgb_threads=2,
        torch_threads=2,
        enable_shap=True,
        shap_lazy=True,
        load_autoencoder=True,
        max_batch_size=500,
        workers=1,
        threads=4,
        sqlite_wal=True,
        log_level="INFO",
        inference_runtime="xgboost",
    ),
    "high_performance": DeploymentProfile(
        name="high_performance",
        xgb_threads=4,
        torch_threads=4,
        enable_shap=True,
        shap_lazy=False,
        load_autoencoder=True,
        max_batch_size=1000,
        workers=2,
        threads=8,
        sqlite_wal=True,
        log_level="INFO",
        inference_runtime="xgboost",
    ),
}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int_env(name: str, default: int, min_value: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def get_profile(profile_name: Optional[str] = None) -> DeploymentProfile:
    """
    Resolve the active DeploymentProfile from `profile_name` or `AI_NIDS_PROFILE`
    (default `'desktop'`), then apply explicit environment variable overrides.
    Raises ValueError on unknown profile names or invalid override values.
    """
    raw_name = profile_name if profile_name is not None else os.environ.get("AI_NIDS_PROFILE", "desktop")
    key = (raw_name or "desktop").strip().lower()
    if key not in PROFILES:
        raise ValueError(
            f"Unknown deployment profile {raw_name!r}. Valid profiles: {sorted(PROFILES.keys())}"
        )

    base = PROFILES[key]
    runtime_override = os.environ.get("AI_NIDS_INFERENCE_RUNTIME")
    inference_runtime = (
        runtime_override.strip().lower()
        if runtime_override and runtime_override.strip()
        else base.inference_runtime
    )

    return replace(
        base,
        enable_shap=_parse_bool_env("AI_NIDS_ENABLE_SHAP", base.enable_shap),
        shap_lazy=_parse_bool_env("AI_NIDS_SHAP_LAZY", base.shap_lazy),
        xgb_threads=_parse_int_env("AI_NIDS_XGB_THREADS", base.xgb_threads, min_value=1),
        torch_threads=_parse_int_env("AI_NIDS_TORCH_THREADS", base.torch_threads, min_value=1),
        load_autoencoder=_parse_bool_env("AI_NIDS_LOAD_AUTOENCODER", base.load_autoencoder),
        max_batch_size=_parse_int_env("AI_NIDS_MAX_BATCH_SIZE", base.max_batch_size, min_value=1),
        inference_runtime=inference_runtime,
    )
