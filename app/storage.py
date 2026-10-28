"""Persistent local storage for AgentTune experiments and human-review annotations.

Maintains both a structured SQLite database (`data/agenttune.db`) and a
backward-compatible newline-delimited JSON log (`data/experiments.jsonl`),
with automatic secret redaction before persistence.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import redact_secrets


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                mode TEXT NOT NULL,
                accepted INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS annotations (
                annotation_id TEXT PRIMARY KEY,
                timestamp_utc TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                strategy TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                verdict TEXT NOT NULL,
                human_score REAL NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.commit()


def sync_jsonl_to_sqlite(history_file: Path, db_path: Path) -> None:
    """Import any JSONL records not yet present in the SQLite database."""
    _init_db(db_path)
    if not history_file.exists():
        return
    with sqlite3.connect(db_path) as conn:
        with history_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = redact_secrets(json.loads(line))
                except json.JSONDecodeError:
                    continue
                exp_id = str(rec.get("experiment_id") or uuid4())
                ts = str(rec.get("timestamp_utc") or "")
                mode = str(rec.get("mode") or "mock")
                accepted = 1 if rec.get("accepted") else 0
                conn.execute(
                    """
                    INSERT OR IGNORE INTO experiments
                    (experiment_id, timestamp_utc, mode, accepted, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (exp_id, ts, mode, accepted, json.dumps(rec, ensure_ascii=False)),
                )
        conn.commit()


def append_experiment(
    record: dict[str, Any],
    history_file: Path,
    db_path: Path,
) -> dict[str, Any]:
    """Sanitize and persist an experiment record to both JSONL and SQLite."""
    sanitized = redact_secrets(record)
    history_file.parent.mkdir(parents=True, exist_ok=True)

    with history_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(sanitized, ensure_ascii=False) + "\n")

    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO experiments
            (experiment_id, timestamp_utc, mode, accepted, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(sanitized.get("experiment_id")),
                str(sanitized.get("timestamp_utc")),
                str(sanitized.get("mode", "mock")),
                1 if sanitized.get("accepted") else 0,
                json.dumps(sanitized, ensure_ascii=False),
            ),
        )
        conn.commit()

    return sanitized


def read_experiments(
    history_file: Path,
    db_path: Path,
    limit: int = 50,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """Read recent experiment records (newest first), optionally filtered by mode."""
    sync_jsonl_to_sqlite(history_file, db_path)
    records: list[dict[str, Any]] = []

    if history_file.exists():
        with history_file.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    rec = redact_secrets(json.loads(line))
                    if mode is None or rec.get("mode") == mode:
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
        return records[-limit:][::-1]

    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        if mode:
            cur = conn.execute(
                "SELECT payload_json FROM experiments WHERE mode = ? ORDER BY rowid DESC LIMIT ?",
                (mode, limit),
            )
        else:
            cur = conn.execute(
                "SELECT payload_json FROM experiments ORDER BY rowid DESC LIMIT ?",
                (limit,),
            )
        for (payload_json,) in cur.fetchall():
            try:
                records.append(redact_secrets(json.loads(payload_json)))
            except json.JSONDecodeError:
                continue
    return records


def get_experiment_by_id(
    experiment_id: str,
    history_file: Path,
    db_path: Path,
) -> dict[str, Any] | None:
    """Retrieve a single experiment record by ID."""
    sync_jsonl_to_sqlite(history_file, db_path)
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT payload_json FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        )
        row = cur.fetchone()
        if row:
            return redact_secrets(json.loads(row[0]))
    return None


def save_annotation(
    *,
    db_path: Path,
    experiment_id: str,
    task_id: str,
    strategy: str,
    verdict: str,
    human_score: float,
    notes: str = "",
    reviewer: str = "reviewer",
) -> dict[str, Any]:
    """Save a human-review judgment for a specific task output."""
    _init_db(db_path)
    annotation = redact_secrets(
        {
            "annotation_id": str(uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_id": experiment_id.strip(),
            "task_id": task_id.strip(),
            "strategy": strategy.strip(),
            "reviewer": reviewer.strip() or "reviewer",
            "verdict": verdict.strip().lower(),
            "human_score": round(float(human_score), 3),
            "notes": notes.strip(),
        }
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO annotations
            (annotation_id, timestamp_utc, experiment_id, task_id, strategy, reviewer, verdict, human_score, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                annotation["annotation_id"],
                annotation["timestamp_utc"],
                annotation["experiment_id"],
                annotation["task_id"],
                annotation["strategy"],
                annotation["reviewer"],
                annotation["verdict"],
                annotation["human_score"],
                annotation["notes"],
            ),
        )
        conn.commit()
    return annotation


def list_annotations(
    db_path: Path,
    experiment_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """List human-review annotations, optionally filtered by experiment_id."""
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        if experiment_id:
            cur = conn.execute(
                """
                SELECT annotation_id, timestamp_utc, experiment_id, task_id, strategy,
                       reviewer, verdict, human_score, notes
                FROM annotations
                WHERE experiment_id = ?
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (experiment_id, limit),
            )
        else:
            cur = conn.execute(
                """
                SELECT annotation_id, timestamp_utc, experiment_id, task_id, strategy,
                       reviewer, verdict, human_score, notes
                FROM annotations
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (limit,),
            )
        rows = cur.fetchall()
    return [
        {
            "annotation_id": r[0],
            "timestamp_utc": r[1],
            "experiment_id": r[2],
            "task_id": r[3],
            "strategy": r[4],
            "reviewer": r[5],
            "verdict": r[6],
            "human_score": r[7],
            "notes": r[8],
        }
        for r in rows
    ]
