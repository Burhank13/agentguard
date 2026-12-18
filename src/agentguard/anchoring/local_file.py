"""LocalFileAnchor: anchors as lines appended to a JSONL file. For development and tests.

Each anchor is one line of canonical JSON:

    {"anchored_at":"2026-12-17T10:00:00.000000Z","from_seq":1,"root":"<hex>","to_seq":42,"v":1}

and its reference is the sha256 of that line, so `fetch` also notices a line that was
edited after it was published (the edited line no longer has that hash).

How much this proves depends on where the file lives. On the same disk as the database,
whoever can rewrite the database can probably rewrite the file too, so this is for dev
and tests. Pointed at write-once or separately administered storage, it becomes a real
witness. The RFC 3161 anchor (later) doesn't depend on where anything is stored.

The file is only ever opened to append or to read. One anchoring process at a time is
assumed (the anchoring run takes a database lock); a thread lock covers threads within it.
"""

import datetime as dt
import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

from agentguard.anchoring.base import AnchorError, AnchorNotFoundError, AnchorRecord, check_range
from agentguard.core.canonical import CanonicalJSONError, canonical_json
from agentguard.core.hashchain import TIMESTAMP_FORMAT, format_timestamp

FORMAT_VERSION = 1
_KEYS = {"v", "root", "from_seq", "to_seq", "anchored_at"}


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class LocalFileAnchor:
    anchor_type = "local_file"

    def __init__(self, path: Path | str, clock: Callable[[], dt.datetime] = _utc_now) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()

    def publish(self, root: str, from_seq: int, to_seq: int) -> str:
        check_range(root, from_seq, to_seq)
        line = canonical_json(
            {
                "v": FORMAT_VERSION,
                "root": root,
                "from_seq": from_seq,
                "to_seq": to_seq,
                "anchored_at": format_timestamp(self._clock()),
            }
        )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as file:  # append only, never truncate
                file.write(line + b"\n")
                file.flush()
                os.fsync(file.fileno())  # on disk before we hand back the reference
        return hashlib.sha256(line).hexdigest()

    def fetch(self, anchor_ref: str) -> AnchorRecord:
        for line in self._lines():
            if hashlib.sha256(line).hexdigest() == anchor_ref:
                return _parse(line)
        raise AnchorNotFoundError(f"no anchor {anchor_ref} in {self.path}")

    def records(self) -> Iterator[tuple[str, AnchorRecord | AnchorError]]:
        """Every line in the file, oldest first. A missing file holds nothing."""
        try:
            lines = self._lines()
        except AnchorNotFoundError:
            return
        for line in lines:
            ref = hashlib.sha256(line).hexdigest()
            try:
                yield ref, _parse(line)
            except AnchorError as exc:
                yield ref, exc

    def _lines(self) -> list[bytes]:
        try:
            return self.path.read_bytes().splitlines()
        except FileNotFoundError:
            raise AnchorNotFoundError(f"anchor file {self.path} does not exist") from None


def _parse(line: bytes) -> AnchorRecord:
    """Read one line back, insisting it is exactly what `publish` would have written."""
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise AnchorError(f"anchor line is not JSON: {exc}") from None
    if not isinstance(data, dict) or set(data) != _KEYS:
        raise AnchorError("anchor line does not have the expected fields")
    if type(data["v"]) is not int or data["v"] != FORMAT_VERSION:  # True == 1 in Python
        raise AnchorError(f"unknown anchor format version {data['v']!r}")
    try:
        exact = canonical_json(data) == line
    except CanonicalJSONError:  # e.g. a float
        exact = False
    if not exact:
        raise AnchorError("anchor line is not in canonical form")
    root, from_seq, to_seq, stamp = (
        data["root"],
        data["from_seq"],
        data["to_seq"],
        data["anchored_at"],
    )
    check_range(root, from_seq, to_seq)
    try:
        anchored_at = dt.datetime.strptime(stamp, TIMESTAMP_FORMAT).replace(tzinfo=dt.UTC)
    except (TypeError, ValueError):
        raise AnchorError("anchored_at is not a UTC timestamp") from None
    return AnchorRecord(root=root, from_seq=from_seq, to_seq=to_seq, anchored_at=anchored_at)
