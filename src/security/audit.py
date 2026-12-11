"""Immutable, hash-chained JSONL security & governance audit trail."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlpipe.config import get_settings


class SecurityAuditLogger:
    """Append-only hash-chained JSONL security audit logger."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self._lock = threading.Lock()

    def _last_hash(self) -> str:
        if not self.log_path.exists():
            return "0" * 64
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                return "0" * 64
            last = json.loads(lines[-1])
            return str(last.get("entry_hash", "0" * 64))
        except Exception:
            return "0" * 64

    def log_event(
        self,
        event_type: str,
        actor: str = "system",
        role: str = "system",
        client_ip: str | None = None,
        outcome: str = "success",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            prev_hash = self._last_hash()
            record: dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "actor": actor,
                "role": role,
                "client_ip": client_ip,
                "outcome": outcome,
                "details": details or {},
                "prev_hash": prev_hash,
            }
            canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
            record["entry_hash"] = hashlib.sha256(canonical).hexdigest()
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            return record

    def read_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(out))


def get_audit_logger() -> SecurityAuditLogger:
    return SecurityAuditLogger(get_settings().paths.audit_log_path)
