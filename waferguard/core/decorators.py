"""Production decorators: circuit_breaker, immutable_audit_log, and timed."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar

import structlog

from waferguard.core.audit import HashChainAuditLog, get_audit_log

logger = structlog.get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

BreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitOpenError(RuntimeError):
    """Raised immediately when a circuit breaker is OPEN."""


class _CircuitBreakerController:
    """Thread-safe state machine for CLOSED -> OPEN -> HALF_OPEN transitions."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock
        self._lock = threading.Lock()
        self._state: BreakerState = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        with self._lock:
            if self._state == "OPEN" and (self._clock() - self._opened_at) >= self.recovery_s:
                self._state = "HALF_OPEN"
                self._half_open_probe_in_flight = False
            return self._state

    def before_call(self) -> None:
        with self._lock:
            if self._state == "OPEN":
                if (self._clock() - self._opened_at) >= self.recovery_s:
                    self._state = "HALF_OPEN"
                    self._half_open_probe_in_flight = False
                else:
                    raise CircuitOpenError("Circuit breaker is OPEN; failing fast.")
            if self._state == "HALF_OPEN":
                if self._half_open_probe_in_flight:
                    raise CircuitOpenError("Circuit breaker HALF_OPEN probe already in flight.")
                self._half_open_probe_in_flight = True

    def on_success(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._failures = 0
            self._half_open_probe_in_flight = False

    def on_failure(self) -> None:
        with self._lock:
            self._half_open_probe_in_flight = False
            if self._state == "HALF_OPEN":
                self._state = "OPEN"
                self._opened_at = self._clock()
                self._failures = self.failure_threshold
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = self._clock()


def circuit_breaker(
    failure_threshold: int = 3,
    recovery_s: float = 30.0,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Wrap sync or async callables with a thread/task-safe circuit breaker."""
    controller = _CircuitBreakerController(
        failure_threshold=failure_threshold,
        recovery_s=recovery_s,
        clock=clock,
    )

    def _decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                controller.before_call()
                try:
                    result = await func(*args, **kwargs)
                except Exception:
                    controller.on_failure()
                    raise
                controller.on_success()
                return result

            _async_wrapper.breaker = controller  # type: ignore[attr-defined]
            _async_wrapper.state = lambda: controller.state  # type: ignore[attr-defined]
            return _async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def _sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            controller.before_call()
            try:
                result = func(*args, **kwargs)
            except Exception:
                controller.on_failure()
                raise
            controller.on_success()
            return result

        _sync_wrapper.breaker = controller  # type: ignore[attr-defined]
        _sync_wrapper.state = lambda: controller.state  # type: ignore[attr-defined]
        return _sync_wrapper

    return _decorator


def _digest_output(result: Any) -> str:
    serialized = json.dumps(result, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sanitize_inputs(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    sig = inspect.signature(func)
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    inputs: dict[str, Any] = {}
    case_id: str | None = None
    for k, v in bound.arguments.items():
        if k == "self":
            continue
        if k == "case_id" and isinstance(v, str):
            case_id = v
        if hasattr(v, "model_dump"):
            inputs[k] = v.model_dump()
        else:
            inputs[k] = v
    return case_id, inputs


def immutable_audit_log(
    event: str = "tool_call",
    log_path: Path | Callable[[], Path] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Log every invocation to an append-only SHA-256 hash-chained JSONL log."""

    def _resolve_log() -> HashChainAuditLog:
        if callable(log_path):
            target = log_path()
        elif isinstance(log_path, Path):
            target = log_path
        else:
            target = Path("artifacts/audit/audit_log.jsonl")
        return get_audit_log(target)

    def _decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                t0 = time.perf_counter()
                result = await func(*args, **kwargs)
                duration_ms = (time.perf_counter() - t0) * 1000.0
                case_id, inputs = _sanitize_inputs(func, args, kwargs)
                _resolve_log().append(
                    event=event,
                    function=func.__qualname__,
                    case_id=case_id,
                    validated_inputs=inputs,
                    output_digest=_digest_output(result),
                    duration_ms=duration_ms,
                )
                return result

            return _async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def _sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            result = func(*args, **kwargs)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            case_id, inputs = _sanitize_inputs(func, args, kwargs)
            _resolve_log().append(
                event=event,
                function=func.__qualname__,
                case_id=case_id,
                validated_inputs=inputs,
                output_digest=_digest_output(result),
                duration_ms=duration_ms,
            )
            return result

        return _sync_wrapper

    return _decorator


def timed(budget_ms: float) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record latency histogram on the wrapper and warn when exceeding budget_ms."""

    def _decorator(func: Callable[P, R]) -> Callable[P, R]:
        latencies_ms: list[float] = []
        lock = threading.Lock()

        def _record(elapsed_ms: float) -> None:
            with lock:
                latencies_ms.append(elapsed_ms)
            if elapsed_ms > budget_ms:
                logger.warning(
                    "sla_budget_exceeded",
                    function=func.__qualname__,
                    elapsed_ms=round(elapsed_ms, 2),
                    budget_ms=budget_ms,
                )

        if asyncio.iscoroutinefunction(func):

            @functools.wraps(func)
            async def _async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                t0 = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    _record((time.perf_counter() - t0) * 1000.0)

            _async_wrapper.latencies_ms = latencies_ms  # type: ignore[attr-defined]
            return _async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def _sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                _record((time.perf_counter() - t0) * 1000.0)

        _sync_wrapper.latencies_ms = latencies_ms  # type: ignore[attr-defined]
        return _sync_wrapper

    return _decorator
