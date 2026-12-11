"""Lightweight SQLite inference store (with Parquet export) for live drift monitoring."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from mlpipe.config import get_settings

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    features_json TEXT NOT NULL,
    probability REAL NOT NULL,
    raw_probability REAL NOT NULL,
    prediction INTEGER NOT NULL,
    is_ood INTEGER NOT NULL,
    ood_score REAL NOT NULL,
    latency_ms REAL NOT NULL,
    shadow_version TEXT,
    shadow_probability REAL,
    shadow_prediction INTEGER
);
"""


class InferenceStore:
    """Thread-safe SQLite store recording live predictions and feature payloads."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
            self._initialized = True
        return conn

    def log_prediction(
        self,
        request_id: str,
        model_version: str,
        model_alias: str,
        features: dict[str, Any],
        probability: float,
        raw_probability: float,
        prediction: int,
        is_ood: bool,
        ood_score: float,
        latency_ms: float,
        shadow_version: str | None = None,
        shadow_probability: float | None = None,
        shadow_prediction: int | None = None,
    ) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        request_id, timestamp_utc, model_version, model_alias,
                        features_json, probability, raw_probability, prediction,
                        is_ood, ood_score, latency_ms,
                        shadow_version, shadow_probability, shadow_prediction
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        datetime.now(timezone.utc).isoformat(),
                        model_version,
                        model_alias,
                        json.dumps(features, sort_keys=True),
                        float(probability),
                        float(raw_probability),
                        int(prediction),
                        int(is_ood),
                        float(ood_score),
                        float(latency_ms),
                        shadow_version,
                        shadow_probability,
                        shadow_prediction,
                    ),
                )
                conn.commit()

    def get_recent(self, limit: int = 500) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)
                ).fetchall()
                return [dict(r) for r in rows]

    def get_feature_dataframe(self, limit: int = 500) -> tuple[pd.DataFrame, list[float]]:
        rows = self.get_recent(limit=limit)
        if not rows:
            return pd.DataFrame(), []
        records = [json.loads(r["features_json"]) for r in rows]
        scores = [float(r["raw_probability"]) for r in rows]
        return pd.DataFrame(records), scores

    def export_parquet(self, out_path: Path, limit: int = 10000) -> Path:
        rows = self.get_recent(limit=limit)
        df = pd.DataFrame(rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
        return out_path


def get_inference_store() -> InferenceStore:
    return InferenceStore(get_settings().paths.inference_store_path)
