"""
Exceptions for the standalone NFStream traffic collector.
"""


class CollectorError(Exception):
    """Base exception for collector failures."""


class CollectorConfigError(CollectorError, ValueError):
    """Raised when collector configuration is invalid or conflicting."""


class CollectorDependencyError(CollectorError, ImportError):
    """Raised when NFStream is missing or an incompatible version is installed."""


class CollectorPermissionError(CollectorError, PermissionError):
    """Raised when live interface capture lacks required privileges (e.g. CAP_NET_RAW)."""


class CollectorRuntimeError(CollectorError, RuntimeError):
    """Raised on unexpected NFStream runtime failures."""
