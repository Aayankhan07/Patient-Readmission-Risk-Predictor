"""Audit retention: archive events past the retention window, then prune (P1 item 12).

Pruning is the only deletion path in the audit store. It writes a JSONL archive
of every removed row, records the SHA-256 of that archive and the hash of the
pruned prefix in an anchor row, and leaves the remaining chain verifiable across
the gap.

    python -m scripts.audit_retention --days 180
    python -m scripts.audit_retention --days 30 --dry-run
"""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from api.utils.audit import archive_and_prune, iter_events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--days",
        type=int,
        default=180,
        help="Retain events newer than this many days (default: 180).",
    )
    parser.add_argument(
        "--archive-dir",
        default="data/audit_archive",
        help="Directory for JSONL archives (default: data/audit_archive).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be archived without deleting anything.",
    )
    args = parser.parse_args()

    cutoff = (datetime.now(timezone.utc) - timedelta(days=args.days)).isoformat()

    if args.dry_run:
        events = iter_events(limit=200)
        stale = [event for event in events if event["recorded_at"] < cutoff]
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "retention_days": args.days,
                    "cutoff": cutoff,
                    "events_checked": len(events),
                    "would_archive": len(stale),
                },
            ),
        )
        return 0

    Path(args.archive_dir).mkdir(parents=True, exist_ok=True)
    result = archive_and_prune(cutoff, args.archive_dir)
    print(json.dumps({"retention_days": args.days, "cutoff": cutoff, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
