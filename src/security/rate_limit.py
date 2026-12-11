"""Per-client sliding-window rate limiter for API protection."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from mlpipe.config import get_settings

from .audit import get_audit_logger


class SlidingWindowRateLimiter:
    """Thread-safe sliding window rate limiter keyed by client identifier."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, client_key: str, max_requests: int, window_seconds: int) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Retry later.",
                    headers={"Retry-After": str(window_seconds)},
                )
            bucket.append(now)


_LIMITER = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _LIMITER


def enforce_rate_limit(request: Request) -> None:
    cfg = get_settings().security
    client_ip = request.client.host if request.client else "unknown"
    api_key = request.headers.get(cfg.api_key_header, "")
    key = f"{client_ip}:{api_key[:8]}" if api_key else client_ip
    try:
        _LIMITER.check(
            key,
            max_requests=cfg.rate_limit_requests,
            window_seconds=cfg.rate_limit_window_seconds,
        )
    except HTTPException:
        get_audit_logger().log_event(
            "RATE_LIMIT_EXCEEDED",
            actor=key,
            role="client",
            client_ip=client_ip,
            outcome="blocked",
            details={"path": request.url.path},
        )
        raise
