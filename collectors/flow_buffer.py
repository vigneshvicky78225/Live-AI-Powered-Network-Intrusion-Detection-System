"""
Bounded thread-safe flow buffer with explicit backpressure tracking (Stage 8.3).
"""

import logging
import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional

from .exceptions import CollectorConfigError
from .models import InternalFlowRecord

logger = logging.getLogger(__name__)

VALID_BACKPRESSURE_POLICIES = ("drop_oldest", "block")


class BoundedFlowBuffer:
    """
    Thread-safe bounded buffer for InternalFlowRecord instances.
    Prevents unbounded memory growth and tracks backpressure drops explicitly.
    """

    def __init__(
        self,
        max_size: int = 2000,
        backpressure_policy: str = "drop_oldest",
        block_timeout: float = 0.5,
    ):
        if max_size <= 0:
            raise CollectorConfigError(f"buffer max_size must be > 0, got {max_size!r}")
        if backpressure_policy not in VALID_BACKPRESSURE_POLICIES:
            raise CollectorConfigError(
                f"Invalid backpressure_policy {backpressure_policy!r}. "
                f"Expected one of {VALID_BACKPRESSURE_POLICIES}."
            )
        self.max_size = max_size
        self.backpressure_policy = backpressure_policy
        self.block_timeout = block_timeout

        self._cond = threading.Condition()
        self._buffer: Deque[InternalFlowRecord] = deque()
        self._enqueued = 0
        self._drained = 0
        self._dropped_backpressure = 0

    def put(self, record: InternalFlowRecord) -> bool:
        """
        Enqueue a flow record. Returns True if enqueued, False if dropped due to
        block timeout; under 'drop_oldest', evicts the oldest record and logs.
        """
        with self._cond:
            if len(self._buffer) >= self.max_size:
                if self.backpressure_policy == "drop_oldest":
                    self._buffer.popleft()
                    self._dropped_backpressure += 1
                    if self._dropped_backpressure in (1, 10, 100) or self._dropped_backpressure % 500 == 0:
                        logger.warning(
                            "Flow buffer full (max_size=%d); dropped oldest flow (total_dropped=%d)",
                            self.max_size,
                            self._dropped_backpressure,
                        )
                else:
                    deadline = time.monotonic() + self.block_timeout
                    while len(self._buffer) >= self.max_size:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self._dropped_backpressure += 1
                            logger.warning(
                                "Flow buffer block timeout (max_size=%d); dropped incoming flow (total_dropped=%d)",
                                self.max_size,
                                self._dropped_backpressure,
                            )
                            return False
                        self._cond.wait(timeout=remaining)

            self._buffer.append(record)
            self._enqueued += 1
            self._cond.notify_all()
            return True

    def drain(self, max_items: Optional[int] = None) -> List[InternalFlowRecord]:
        """Pop up to max_items (or all) records in FIFO order."""
        with self._cond:
            count = len(self._buffer) if max_items is None else min(max_items, len(self._buffer))
            items = [self._buffer.popleft() for _ in range(count)]
            self._drained += len(items)
            if items:
                self._cond.notify_all()
            return items

    def stats(self) -> Dict[str, int]:
        """Return thread-safe buffer metrics."""
        with self._cond:
            return {
                "current_size": len(self._buffer),
                "max_size": self.max_size,
                "enqueued": self._enqueued,
                "drained": self._drained,
                "dropped_backpressure": self._dropped_backpressure,
            }
