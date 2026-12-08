"""In-memory live model health tracker & circuit breaker for fail-open routing.

Tracks per-`(provider, model)` failures observed during `llm_execution`, `delegation`, and
`critique_gate` so degraded or unentitled models enter a bounded cooldown instead of failing
repeatedly on every turn.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any


@dataclass
class _ModelHealthState:
    provider: str
    model: str
    consecutive_failures: int = 0
    total_failures: int = 0
    total_successes: int = 0
    cooldown_until: float = 0.0
    last_failure_ts: float = 0.0
    last_success_ts: float = 0.0
    last_category: str = ""
    last_error: str = ""


def classify_execution_error(exc: BaseException) -> str:
    """Bucket a provider execution exception into a canonical health category."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    msg = str(exc or "").lower()

    if status in (400, 403, 404, 422) or any(
        tok in msg
        for tok in (
            "model_not_supported",
            "model_not_found",
            "unsupported model",
            "does not exist",
            "not enabled for",
            "access denied",
        )
    ):
        return "entitlement"
    if status == 429 or "rate limit" in msg or "ratelimit" in msg or "too many requests" in msg:
        return "rate_limit"
    if isinstance(status, int) and status >= 500:
        return "server_error"
    if any(tok in msg for tok in ("502", "503", "504", "overloaded", "service unavailable", "bad gateway")):
        return "server_error"
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return "timeout"
    return "other"


class ModelHealthTracker:
    """Thread-safe circuit breaker per `(provider, model)` with bounded exponential cooldown."""

    def __init__(
        self,
        *,
        transient_failure_threshold: int = 2,
        base_cooldown_seconds: float = 60.0,
        max_cooldown_seconds: float = 300.0,
        entitlement_cooldown_seconds: float = 900.0,
    ) -> None:
        self._lock = threading.Lock()
        self._states: dict[tuple[str, str], _ModelHealthState] = {}
        self.transient_failure_threshold = max(1, int(transient_failure_threshold))
        self.base_cooldown_seconds = max(1.0, float(base_cooldown_seconds))
        self.max_cooldown_seconds = max(self.base_cooldown_seconds, float(max_cooldown_seconds))
        self.entitlement_cooldown_seconds = max(10.0, float(entitlement_cooldown_seconds))

    @staticmethod
    def _key(provider: str, model: str) -> tuple[str, str]:
        return (str(provider or "").strip().lower(), str(model or "").strip().lower())

    def is_healthy(
        self,
        provider: str,
        model: str,
        *,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Return `(healthy, status_reason)` for `(provider, model)`."""
        key = self._key(provider, model)
        if not key[1]:
            return True, "ok"
        ref = time.time() if now is None else float(now)
        with self._lock:
            st = self._states.get(key)
            if st is None:
                return True, "ok"
            if st.cooldown_until > ref:
                remaining = max(1.0, st.cooldown_until - ref)
                return False, f"health_cooldown:{st.last_category or 'error'}:{remaining:.0f}s"
            if st.consecutive_failures > 0 and st.cooldown_until > 0.0:
                return True, "half_open_probe"
            return True, "ok"

    def record_success(
        self,
        provider: str,
        model: str,
        *,
        now: float | None = None,
    ) -> None:
        key = self._key(provider, model)
        if not key[1]:
            return
        ref = time.time() if now is None else float(now)
        with self._lock:
            st = self._states.get(key)
            if st is None:
                st = _ModelHealthState(provider=key[0], model=key[1])
                self._states[key] = st
            st.consecutive_failures = 0
            st.cooldown_until = 0.0
            st.total_successes += 1
            st.last_success_ts = ref

    def record_failure(
        self,
        provider: str,
        model: str,
        *,
        category: str,
        error: str = "",
        now: float | None = None,
    ) -> float:
        """Record a failure and return the cooldown duration applied (0.0 if still closed)."""
        key = self._key(provider, model)
        if not key[1]:
            return 0.0
        ref = time.time() if now is None else float(now)
        cat = str(category or "other").strip().lower()
        with self._lock:
            st = self._states.get(key)
            if st is None:
                st = _ModelHealthState(provider=key[0], model=key[1])
                self._states[key] = st
            st.consecutive_failures += 1
            st.total_failures += 1
            st.last_failure_ts = ref
            st.last_category = cat
            st.last_error = str(error or "")[:200]

            cooldown = 0.0
            if cat == "entitlement":
                cooldown = self.entitlement_cooldown_seconds
            elif cat in ("rate_limit", "server_error", "timeout"):
                if st.consecutive_failures >= self.transient_failure_threshold:
                    exponent = st.consecutive_failures - self.transient_failure_threshold
                    cooldown = min(
                        self.max_cooldown_seconds,
                        self.base_cooldown_seconds * (2 ** min(exponent, 4)),
                    )
            if cooldown > 0.0:
                st.cooldown_until = max(st.cooldown_until, ref + cooldown)
            return cooldown

    def snapshot(self, *, now: float | None = None) -> list[dict[str, Any]]:
        """Return a JSON-safe snapshot of tracked models for `/trismegistus health`."""
        ref = time.time() if now is None else float(now)
        out: list[dict[str, Any]] = []
        with self._lock:
            for st in sorted(self._states.values(), key=lambda s: (s.provider, s.model)):
                rem = max(0.0, st.cooldown_until - ref)
                if rem > 0.0:
                    circuit = "open"
                elif st.consecutive_failures > 0 and st.cooldown_until > 0.0:
                    circuit = "half_open"
                else:
                    circuit = "closed"
                out.append(
                    {
                        "provider": st.provider,
                        "model": st.model,
                        "circuit": circuit,
                        "cooldown_remaining_s": round(rem, 1),
                        "consecutive_failures": st.consecutive_failures,
                        "total_failures": st.total_failures,
                        "total_successes": st.total_successes,
                        "last_category": st.last_category,
                    }
                )
        return out

    def clear(self) -> None:
        with self._lock:
            self._states.clear()


_GLOBAL_HEALTH_TRACKER = ModelHealthTracker()


def get_health_tracker() -> ModelHealthTracker:
    return _GLOBAL_HEALTH_TRACKER


def clear_health_tracker() -> None:
    _GLOBAL_HEALTH_TRACKER.clear()
