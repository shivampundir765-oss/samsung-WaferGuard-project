"""Tamper-evident append-only SHA-256 hash-chain audit logger."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH: str = "0" * 64


def _canonical_json(payload: dict[str, Any]) -> str:
    """Serialize payload deterministically for hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_record_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute SHA-256 over prev_hash concatenated with canonical JSON payload."""
    material = (prev_hash + _canonical_json(payload)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


class AuditIntegrityError(RuntimeError):
    """Raised when audit log hash-chain verification detects tampering."""


class HashChainAuditLog:
    """Append-only JSONL audit log with chained SHA-256 integrity hashes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _read_last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS_HASH
        last_line = ""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return GENESIS_HASH
        record = json.loads(last_line)
        return str(record["record_hash"])

    def append(
        self,
        *,
        event: str,
        function: str,
        case_id: str | None,
        validated_inputs: dict[str, Any],
        output_digest: str,
        duration_ms: float,
    ) -> dict[str, Any]:
        """Append a single tamper-evident audit entry and return the written record."""
        with self._lock:
            prev_hash = self._read_last_hash()
            payload: dict[str, Any] = {
                "timestamp": datetime.now(tz=UTC).isoformat(),
                "event": event,
                "case_id": case_id,
                "function": function,
                "validated_inputs": validated_inputs,
                "output_digest": output_digest,
                "duration_ms": round(duration_ms, 3),
                "prev_hash": prev_hash,
            }
            record_hash = compute_record_hash(prev_hash, payload)
            record = {**payload, "record_hash": record_hash}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical_json(record) + "\n")
                fh.flush()
            return record

    def verify_chain(self) -> bool:
        """Verify every line in the audit log; return True or raise AuditIntegrityError."""
        if not self.path.exists():
            return True
        expected_prev = GENESIS_HASH
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record: dict[str, Any] = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise AuditIntegrityError(f"Corrupt JSON at line {line_no}") from exc

                actual_prev = record.get("prev_hash")
                actual_hash = record.get("record_hash")
                if actual_prev != expected_prev:
                    raise AuditIntegrityError(
                        f"Chain break at line {line_no}: expected prev_hash {expected_prev}, "
                        f"got {actual_prev}"
                    )
                payload = {k: v for k, v in record.items() if k != "record_hash"}
                recomputed = compute_record_hash(expected_prev, payload)
                if actual_hash != recomputed:
                    raise AuditIntegrityError(
                        f"Tampered record at line {line_no}: expected hash {recomputed}, "
                        f"got {actual_hash}"
                    )
                expected_prev = actual_hash
        return True


_AUDIT_CACHE_LOCK = threading.Lock()
_AUDIT_LOG_CACHE: dict[Path, HashChainAuditLog] = {}


def get_audit_log(path: Path) -> HashChainAuditLog:
    """Return a shared HashChainAuditLog instance per resolved path for lock safety."""
    resolved = path.resolve()
    with _AUDIT_CACHE_LOCK:
        instance = _AUDIT_LOG_CACHE.get(resolved)
        if instance is None:
            instance = HashChainAuditLog(resolved)
            _AUDIT_LOG_CACHE[resolved] = instance
        return instance
