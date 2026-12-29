"""Durable JSONL handoff from the trajectory producer to notification consumers."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


OUTBOX = "logs/notification-outbox.jsonl"
DAILY_READY = "daily_trajectory_ready"


def read_events(jobs):
    try:
        data = (jobs / OUTBOX).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def append_events(jobs, events):
    """Add stable event IDs and publish the full JSONL file with one rename."""
    if not events:
        return []
    path = jobs / OUTBOX
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o2770)
    # Production writers are Linux processes. Windows is used for isolated local tests.
    with path.with_suffix(".lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        current = read_events(jobs)
        seen = {entry["id"] for entry in current}
        added = []
        for event in events:
            if event["id"] not in seen:
                seen.add(event["id"])
                added.append(event)
        if not added:
            return added
        file = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                  prefix=".notification-outbox-", delete=False)
        target = Path(file.name)
        try:
            with file:
                for entry in (*current, *added):
                    file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                file.flush()
                os.fsync(file.fileno())
            # Restore the group/ACL mask after NamedTemporaryFile used mode 0600.
            target.chmod(0o660)
            target.replace(path)
        finally:
            target.unlink(missing_ok=True)
        return added
