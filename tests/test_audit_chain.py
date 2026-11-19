"""Audit store tests: chaining, tamper detection, retention anchors."""

import sqlite3

from api.utils.audit import (
    append_event,
    append_events,
    archive_and_prune,
    iter_events,
    verify_chain,
)


def _db(tmp_path):
    return str(tmp_path / "audit.db")


def test_events_chain_and_verify(tmp_path):
    db = _db(tmp_path)
    for index in range(3):
        append_event(
            action="predict",
            actor="clinician-1",
            actor_role="clinician",
            payload={"risk_score": index / 10},
            patient_id=f"patient-{index}",
            db_path=db,
        )

    state = verify_chain(db)
    assert state["verified"] is True
    assert state["events"] == 3
    events = iter_events(db_path=db)
    assert events[0]["seq"] > events[-1]["seq"]  # newest first
    assert events[0]["prev_hash"] == events[1]["entry_hash"]


def test_tampering_is_detected(tmp_path):
    db = _db(tmp_path)
    append_event(
        action="predict",
        actor="clinician-1",
        actor_role="clinician",
        payload={"risk_score": 0.1},
        patient_id="p-1",
        db_path=db,
    )
    append_event(
        action="predict",
        actor="clinician-1",
        actor_role="clinician",
        payload={"risk_score": 0.2},
        patient_id="p-2",
        db_path=db,
    )

    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE audit_events SET payload = ? WHERE seq = 1",
            ('{"risk_score":0.9}',),
        )
        conn.commit()

    state = verify_chain(db)
    assert state["verified"] is False
    assert state["broken"]["seq"] == 1


def test_bulk_append_keeps_the_chain_continuous(tmp_path):
    db = _db(tmp_path)
    append_events(
        [
            {
                "action": "predict_batch",
                "actor": "clinician-1",
                "actor_role": "clinician",
                "patient_id": f"row-{index}",
                "payload": {"risk_score": 0.1 * index},
            }
            for index in range(5)
        ],
        db_path=db,
    )
    state = verify_chain(db)
    assert state["verified"] is True
    assert state["events"] == 5


def test_retention_archives_and_anchors(tmp_path):
    db = _db(tmp_path)
    append_event(
        action="predict",
        actor="clinician-1",
        actor_role="clinician",
        payload={"risk_score": 0.1},
        patient_id="old-1",
        db_path=db,
    )
    append_event(
        action="predict",
        actor="clinician-1",
        actor_role="clinician",
        payload={"risk_score": 0.2},
        patient_id="new-1",
        db_path=db,
    )

    cutoff = "9999-01-01T00:00:00+00:00"  # everything is older than this
    result = archive_and_prune(cutoff, str(tmp_path / "archive"), db_path=db)

    assert result["archived"] == 2
    assert result["anchor_hash"]
    state = verify_chain(db)
    assert state["events"] == 0
    assert state["anchors"] == 1
    assert state["verified"] is True
