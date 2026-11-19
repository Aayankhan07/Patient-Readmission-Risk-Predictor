"""Lineage helpers: dataset fingerprints and repository revision.

Every training run tags itself with the dataset hash and git SHA so that a served
score can be traced back to an exact dataset and commit.
"""

from __future__ import annotations

import hashlib
import os
import subprocess

from src.utils.config import RAW_DATA_PATH


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(path: str | None = None) -> dict:
    path = path or RAW_DATA_PATH
    if not os.path.exists(path):
        return {"dataset_path": path, "dataset_sha256": None, "dataset_bytes": None}
    try:
        display_path = os.path.relpath(path).replace("\\", "/")
    except ValueError:
        # Windows: a file on another drive has no relative path from cwd, and a
        # fingerprint must not fail because of where the extract happens to live.
        display_path = os.path.abspath(path).replace("\\", "/")

    return {
        "dataset_path": display_path,
        "dataset_sha256": sha256_file(path),
        "dataset_bytes": os.path.getsize(path),
    }


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except Exception:
        return "unknown"


def git_is_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return True


def lineage_tags() -> dict:
    """Flat tag dictionary suitable for ``mlflow.set_tags``."""
    tags = {**dataset_fingerprint(), "git_sha": git_sha(), "git_dirty": str(git_is_dirty())}
    return {key: str(value) for key, value in tags.items() if value is not None}
