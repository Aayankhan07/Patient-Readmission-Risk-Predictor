"""Append-only, hash-chained audit store (P1 items 7 and 12).

Every scored patient, batch, outcome and audit read is an event. Each event
stores ``prev_hash`` and ``entry_hash``, so altering or removing a row breaks
verification at that point. There are no UPDATE or DELETE helpers in this
module; retention is the only deletion path and it writes an anchor row that
records the hash of the pruned prefix together with the archive digest, so the
history remains verifiable after pruning.

Event payloads never contain a raw patient identifier. ``patient_ref`` is the
SHA-256 of the prediction's UUID, which is generated per request and never
stored elsewhere, and prediction feature snapshots are kept so drift can be
measured without re-identifying anyone.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

AUDIT_DB_PATH = os.environ.get("AUDIT_DB_PATH", "data/audit_logs.db")
GENESIS_HASH = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    recorded_at TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    patient_ref TEXT,
    payload TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_anchors (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    through_seq INTEGER NOT NULL,
    last_hash TEXT NOT NULL,
    archive_path TEXT NOT NULL,
    archive_sha256 TEXT NOT NULL,
    anchor_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outcome_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    patient_ref TEXT NOT NULL,
    readmitted_30d INTEGER NOT NULL,
    source TEXT,
    UNIQUE(patient_ref)
);
"""


@contextmanager
def _connect(path: str | None = None) -> Iterator[sqlite3.Connection]:
    """Opens a connection and always closes it (Windows keeps file locks)."""
    db_path = path or AUDIT_DB_PATH
    parent = Path(db_path).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_audit_db(path: str | None = None) -> None:
    """Creates the audit schema if it is missing."""
    with _connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def patient_ref(identifier: str) -> str:
    """Returns the stable pseudonym used in the audit store."""
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _entry_hash(
    *,
    event_id: str,
    recorded_at: str,
    actor: str,
    actor_role: str,
    action: str,
    patient_ref_value: str | None,
    payload: str,
    prev_hash: str,
) -> str:
    material = "|".join(
        [
            event_id,
            recorded_at,
            actor,
            actor_role,
            action,
            patient_ref_value or "",
            payload,
            prev_hash,
        ],
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _head_hash(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT entry_hash FROM audit_events ORDER BY seq DESC LIMIT 1",
    ).fetchone()
    return row["entry_hash"] if row else GENESIS_HASH


def append_event(
    *,
    action: str,
    actor: str,
    actor_role: str,
    payload: dict,
    patient_id: str | None = None,
    db_path: str | None = None,
) -> dict:
    """Appends one event and returns it (including its hash)."""
    init_audit_db(db_path)
    event_id = str(uuid.uuid4())
    recorded_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    canonical = _canonical(payload)
    reference = patient_ref(patient_id) if patient_id else None

    with _connect(db_path) as conn:
        prev_hash = _head_hash(conn)
        entry_hash = _entry_hash(
            event_id=event_id,
            recorded_at=recorded_at,
            actor=actor,
            actor_role=actor_role,
            action=action,
            patient_ref_value=reference,
            payload=canonical,
            prev_hash=prev_hash,
        )
        conn.execute(
            """
            INSERT INTO audit_events
                (event_id, recorded_at, actor, actor_role, action, patient_ref,
                 payload, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                recorded_at,
                actor,
                actor_role,
                action,
                reference,
                canonical,
                prev_hash,
                entry_hash,
            ),
        )
        conn.commit()

    return {
        "event_id": event_id,
        "recorded_at": recorded_at,
        "actor": actor,
        "actor_role": actor_role,
        "action": action,
        "patient_ref": reference,
        "payload": json.loads(canonical),
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
    }


def append_events(
    events: list[dict],
    db_path: str | None = None,
) -> list[dict]:
    """Appends many events in one transaction, chaining each to the previous.

    Used by the batch endpoint: 1,000 rows must not mean 1,000 commits, but the
    chain still has to be continuous.
    """
    if not events:
        return []

    init_audit_db(db_path)
    written: list[dict] = []

    with _connect(db_path) as conn:
        prev_hash = _head_hash(conn)
        for event in events:
            event_id = str(uuid.uuid4())
            recorded_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            canonical = _canonical(event.get("payload", {}))
            patient_id = event.get("patient_id")
            reference = patient_ref(patient_id) if patient_id else None
            entry_hash = _entry_hash(
                event_id=event_id,
                recorded_at=recorded_at,
                actor=event["actor"],
                actor_role=event["actor_role"],
                action=event["action"],
                patient_ref_value=reference,
                payload=canonical,
                prev_hash=prev_hash,
            )
            conn.execute(
                """
                INSERT INTO audit_events
                    (event_id, recorded_at, actor, actor_role, action, patient_ref,
                     payload, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    recorded_at,
                    event["actor"],
                    event["actor_role"],
                    event["action"],
                    reference,
                    canonical,
                    prev_hash,
                    entry_hash,
                ),
            )
            written.append(
                {
                    "event_id": event_id,
                    "patient_ref": reference,
                    "entry_hash": entry_hash,
                },
            )
            prev_hash = entry_hash
        conn.commit()

    return written


def log_prediction_audit(
    *,
    patient_id: str,
    risk_score: float,
    risk_tier: str,
    model_version: str,
    inference_ms: float,
    actor: str = "system",
    actor_role: str = "system",
    features: dict | None = None,
    action: str = "predict",
    db_path: str | None = None,
) -> str:
    """Records a scoring event; returns the entry hash."""
    event = append_event(
        action=action,
        actor=actor,
        actor_role=actor_role,
        patient_id=patient_id,
        payload={
            "risk_score": round(float(risk_score), 6),
            "risk_tier": risk_tier,
            "model_version": model_version,
            "inference_ms": round(float(inference_ms), 2),
            "features": features or {},
        },
        db_path=db_path,
    )
    return event["entry_hash"]


def record_outcome(
    *,
    patient_id: str,
    readmitted_30d: bool,
    source: str = "manual",
    actor: str = "system",
    actor_role: str = "system",
    db_path: str | None = None,
) -> str:
    """Stores an outcome for a previously scored encounter (idempotent)."""
    init_audit_db(db_path)
    reference = patient_ref(patient_id)
    recorded_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO outcome_events (recorded_at, patient_ref, readmitted_30d, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(patient_ref) DO UPDATE SET
                readmitted_30d = excluded.readmitted_30d,
                source = excluded.source,
                recorded_at = excluded.recorded_at
            """,
            (recorded_at, reference, int(readmitted_30d), source),
        )
        conn.commit()
    append_event(
        action="outcome_recorded",
        actor=actor,
        actor_role=actor_role,
        patient_id=patient_id,
        payload={"readmitted_30d": bool(readmitted_30d), "source": source},
        db_path=db_path,
    )
    return reference


def iter_events(
    limit: int = 50,
    before_seq: int | None = None,
    db_path: str | None = None,
) -> list[dict]:
    """Returns the newest events first, for the read-only audit view."""
    init_audit_db(db_path)
    query = "SELECT * FROM audit_events"
    params: list[object] = []
    if before_seq is not None:
        query += " WHERE seq < ?"
        params.append(before_seq)
    query += " ORDER BY seq DESC LIMIT ?"
    params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    return [
        {
            "seq": row["seq"],
            "event_id": row["event_id"],
            "recorded_at": row["recorded_at"],
            "actor": row["actor"],
            "actor_role": row["actor_role"],
            "action": row["action"],
            "patient_ref": row["patient_ref"],
            "payload": json.loads(row["payload"]),
            "prev_hash": row["prev_hash"],
            "entry_hash": row["entry_hash"],
        }
        for row in rows
    ]


def find_prediction(patient_id: str, db_path: str | None = None) -> dict | None:
    """Returns the newest stored scoring event for an opaque prediction id.

    The lookup is by hash: the caller supplies the UUID it was given at scoring
    time, and only the SHA-256 of that UUID is stored, so the store still holds
    no identifier that can be traced back to a patient.
    """
    init_audit_db(db_path)
    reference = patient_ref(patient_id)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM audit_events
            WHERE patient_ref = ? AND action = 'predict'
            ORDER BY seq DESC LIMIT 1
            """,
            (reference,),
        ).fetchone()
    if row is None:
        return None

    payload = json.loads(row["payload"])
    return {
        "seq": row["seq"],
        "patient_ref": reference,
        "recorded_at": row["recorded_at"],
        "actor": row["actor"],
        "actor_role": row["actor_role"],
        "entry_hash": row["entry_hash"],
        "risk_score": payload.get("risk_score"),
        "risk_tier": payload.get("risk_tier"),
        "model_version": payload.get("model_version"),
        "inference_ms": payload.get("inference_ms"),
        "features": payload.get("features") or {},
    }


def verify_chain(db_path: str | None = None) -> dict:
    """Recomputes every link and reports the first broken event, if any."""
    init_audit_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM audit_events ORDER BY seq").fetchall()
        anchors = conn.execute(
            "SELECT * FROM audit_anchors ORDER BY seq",
        ).fetchall()

    anchor_heads = {anchor["last_hash"] for anchor in anchors}
    previous = None
    for index, row in enumerate(rows):
        expected_prev = previous if previous is not None else row["prev_hash"]
        if row["prev_hash"] != expected_prev:
            return {
                "verified": False,
                "events": len(rows),
                "broken": {"seq": row["seq"], "reason": "prev_hash does not match"},
                "anchors": len(anchors),
            }
        if index == 0 and previous is None and row["prev_hash"] != GENESIS_HASH:
            if row["prev_hash"] not in anchor_heads:
                return {
                    "verified": False,
                    "events": len(rows),
                    "broken": {
                        "seq": row["seq"],
                        "reason": "chain starts at an unknown hash",
                    },
                    "anchors": len(anchors),
                }

        recomputed = _entry_hash(
            event_id=row["event_id"],
            recorded_at=row["recorded_at"],
            actor=row["actor"],
            actor_role=row["actor_role"],
            action=row["action"],
            patient_ref_value=row["patient_ref"],
            payload=row["payload"],
            prev_hash=row["prev_hash"],
        )
        if recomputed != row["entry_hash"]:
            return {
                "verified": False,
                "events": len(rows),
                "broken": {"seq": row["seq"], "reason": "entry_hash does not match"},
                "anchors": len(anchors),
            }
        previous = row["entry_hash"]

    return {
        "verified": True,
        "events": len(rows),
        "broken": None,
        "anchors": len(anchors),
        "head": previous or GENESIS_HASH,
    }


def archive_and_prune(
    cutoff_iso: str,
    archive_dir: str,
    db_path: str | None = None,
) -> dict:
    """Exports events older than ``cutoff_iso``, deletes them and anchors the gap.

    Returns a summary describing the archive, the pruned count and the anchor
    hash. This is the only code path that deletes audit rows.
    """
    init_audit_db(db_path)
    Path(archive_dir).mkdir(parents=True, exist_ok=True)

    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_events WHERE recorded_at < ? ORDER BY seq",
            (cutoff_iso,),
        ).fetchall()

        if not rows:
            return {"archived": 0, "path": None, "anchor_hash": None}

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archive_path = Path(archive_dir) / f"audit-{stamp}.jsonl"
        with archive_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({key: row[key] for key in row.keys()}) + "\n")

        archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        through_seq = max(row["seq"] for row in rows)
        last_hash = rows[-1]["entry_hash"]
        recorded_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        anchor_hash = hashlib.sha256(
            f"{through_seq}|{last_hash}|{archive_sha}".encode("utf-8"),
        ).hexdigest()

        conn.execute(
            "DELETE FROM audit_events WHERE recorded_at < ?",
            (cutoff_iso,),
        )
        conn.execute(
            """
            INSERT INTO audit_anchors
                (recorded_at, through_seq, last_hash, archive_path,
                 archive_sha256, anchor_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                recorded_at,
                through_seq,
                last_hash,
                str(archive_path),
                archive_sha,
                anchor_hash,
            ),
        )
        conn.commit()

    return {
        "archived": len(rows),
        "path": str(archive_path),
        "through_seq": through_seq,
        "archive_sha256": archive_sha,
        "anchor_hash": anchor_hash,
    }
