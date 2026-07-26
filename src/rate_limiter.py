"""
rate_limiter.py — Session-based rate limiting for the AML agent.

Default policy: 5 requests / 30 seconds per session. Implemented as a
sliding-window counter so bursts are smoothed rather than reset on a
fixed clock boundary.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from typing import Deque, Dict, Optional

from src.utils import get_logger

logger = get_logger(__name__)

DEFAULT_MAX_REQUESTS = 5
DEFAULT_WINDOW_SECONDS = 30.0


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: float
    message: Optional[str] = None


class RateLimiter:
    """Thread-safe sliding-window rate limiter keyed by session id."""

    def __init__(
        self,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._history: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, session_id: str = "default") -> RateLimitResult:
        """Check (and record, if allowed) a request for `session_id`."""
        now = time.monotonic()
        with self._lock:
            history = self._history[session_id]

            # Drop timestamps outside the sliding window
            while history and now - history[0] > self.window_seconds:
                history.popleft()

            if len(history) >= self.max_requests:
                retry_after = self.window_seconds - (now - history[0])
                logger.warning(
                    "Rate limit exceeded for session=%s (%d req / %ds window)",
                    session_id, self.max_requests, self.window_seconds,
                )
                return RateLimitResult(
                    allowed=False,
                    remaining=0,
                    retry_after_seconds=max(0.0, round(retry_after, 1)),
                    message=(
                        f"⏳ You're sending requests a bit fast — please wait "
                        f"{max(0.0, round(retry_after, 1))}s before your next query "
                        f"(limit: {self.max_requests} requests / {int(self.window_seconds)}s)."
                    ),
                )

            history.append(now)
            remaining = self.max_requests - len(history)
            return RateLimitResult(allowed=True, remaining=remaining, retry_after_seconds=0.0)

    def reset(self, session_id: Optional[str] = None) -> None:
        with self._lock:
            if session_id is None:
                self._history.clear()
            else:
                self._history.pop(session_id, None)


rate_limiter = RateLimiter()
