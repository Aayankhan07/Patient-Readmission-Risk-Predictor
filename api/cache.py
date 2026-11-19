"""Bounded caching and failure isolation (P1 item 10).

The in-memory prediction cache used to be an unbounded dict, so a long-running
process grew without limit. It is now a TTL cache with a hard item cap. The
explanation path can be slow or broken while scoring still works, so it is
guarded by a circuit breaker that fails fast instead of queueing requests
against a dead dependency.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from cachetools import TTLCache

T = TypeVar("T")

DEFAULT_TTL_SECONDS = 3600
DEFAULT_MAX_ITEMS = 2000


class BoundedTTLCache:
    """Thread-safe TTL cache with a maximum item count."""

    def __init__(
        self,
        maxsize: int = DEFAULT_MAX_ITEMS,
        ttl: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._cache: TTLCache[str, Any] = TTLCache(maxsize=maxsize, ttl=ttl)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            try:
                value = self._cache[key]
            except KeyError:
                self.misses += 1
                return default
            self.hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._cache[key] = value

    def pop(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._cache.pop(key, default)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "items": len(self._cache),
                "max_items": int(self._cache.maxsize),
                "hits": self.hits,
                "misses": self.misses,
            }


class CircuitOpenError(RuntimeError):
    """Raised when a call is rejected because the breaker is open."""


@dataclass
class CircuitBreaker:
    """Consecutive-failure breaker with a cooldown window.

    States: ``closed`` (calls pass), ``open`` (calls fail fast until the cooldown
    elapses), ``half_open`` (one trial call decides whether to close again).
    """

    failure_threshold: int = 3
    reset_timeout: float = 30.0
    _failures: int = 0
    _opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                return "half_open"
            return "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    def call(self, func: Callable[[], T]) -> T:
        if self.state() == "open":
            raise CircuitOpenError("explanation circuit is open")
        try:
            result = func()
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result

    def retry_after(self) -> int:
        with self._lock:
            if self._opened_at is None:
                return 0
            remaining = self.reset_timeout - (time.monotonic() - self._opened_at)
            return max(0, int(round(remaining)))
