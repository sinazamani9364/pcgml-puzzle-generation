#!/usr/bin/env python
"""Give each SLURM job its own copy of the LLM response cache, and merge it back afterwards.

SQLite's locking does not work across nodes on the cluster's shared filesystem: two verifier
jobs writing the shared cache at once corrupted it (jobs 191705/191706, "database disk image is
malformed"). So a job works on a node-local copy, and only this script touches the shared file,
one job at a time, under a mkdir lock (atomic on network filesystems, unlike flock).

    python scripts/cache_sync.py checkout <local.sqlite>   # shared -> local copy
    python scripts/cache_sync.py checkin  <local.sqlite>   # local rows -> shared (new keys only)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "outputs" / "cache" / "llm_cache.sqlite"
LOCK = SHARED.with_suffix(".lock")
SCHEMA = "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, t REAL)"


@contextmanager
def locked(timeout: float = 1800.0):
    t0 = time.time()
    while True:
        try:
            LOCK.mkdir(parents=True)
            break
        except FileExistsError:
            # A job killed mid-sync leaves the lock behind; syncs take seconds, so an hour-old lock is stale.
            if time.time() - LOCK.stat().st_mtime > 3600:
                print(f"removing stale lock {LOCK}", file=sys.stderr)
                shutil.rmtree(LOCK, ignore_errors=True)
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError(f"cache lock {LOCK} held for {timeout:.0f}s")
            time.sleep(2)
    (LOCK / "owner").write_text(f"{os.environ.get('SLURM_JOB_ID', '')} pid={os.getpid()}\n")
    try:
        yield
    finally:
        shutil.rmtree(LOCK, ignore_errors=True)


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path), timeout=60)
    db.execute("PRAGMA journal_mode=DELETE")  # no -wal/-shm side files on the shared filesystem
    db.execute(SCHEMA)
    return db


def count(db: sqlite3.Connection) -> int:
    return db.execute("SELECT count(*) FROM cache").fetchone()[0]


def checkout(local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    local.unlink(missing_ok=True)
    with locked():
        if not SHARED.exists():
            connect(local).close()
            print(f"cache checkout: no shared cache yet; empty {local}")
            return
        src = connect(SHARED)
        ok = src.execute("PRAGMA quick_check").fetchone()[0]
        if ok != "ok":
            raise SystemExit(f"shared cache {SHARED} is damaged ({ok}); restore it before running jobs")
        dst = sqlite3.connect(str(local))
        src.backup(dst)  # consistent copy
        n = count(dst)
        src.close()
        dst.close()
    print(f"cache checkout: {n} rows -> {local}")


def checkin(local: Path) -> None:
    if not local.exists():
        print(f"cache checkin: {local} missing; nothing to merge")
        return
    with locked():
        SHARED.parent.mkdir(parents=True, exist_ok=True)
        db = connect(SHARED)
        before = count(db)
        db.execute("ATTACH DATABASE ? AS job", (str(local),))
        db.execute("INSERT OR IGNORE INTO main.cache SELECT k, v, t FROM job.cache")
        db.commit()
        db.execute("DETACH DATABASE job")
        after = count(db)
        db.close()
    print(f"cache checkin: +{after - before} rows -> {SHARED} ({after} total)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["checkout", "checkin"])
    ap.add_argument("local", type=Path)
    a = ap.parse_args()
    (checkout if a.action == "checkout" else checkin)(a.local)


if __name__ == "__main__":
    main()
