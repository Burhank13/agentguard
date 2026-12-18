"""LocalFileAnchor: round trip, append-only, and a file edited after publishing."""

import datetime as dt
import hashlib
import json
import threading
from pathlib import Path

import pytest

from agentguard.anchoring.base import (
    Anchor,
    AnchorError,
    AnchorNotFoundError,
    AnchorRecord,
    ListableAnchor,
    check_range,
)
from agentguard.anchoring.local_file import LocalFileAnchor
from agentguard.core.merkle import merkle_root

NOW = dt.datetime(2026, 12, 17, 10, 0, 0, 123456, tzinfo=dt.UTC)
ROOT = merkle_root([hashlib.sha256(b"entry").hexdigest()])
OTHER_ROOT = hashlib.sha256(b"other").hexdigest()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "anchors" / "anchors.jsonl"  # parent does not exist yet


@pytest.fixture
def anchor(path: Path) -> LocalFileAnchor:
    return LocalFileAnchor(path, clock=lambda: NOW)


def test_is_an_anchor(anchor: LocalFileAnchor) -> None:
    witness: Anchor = anchor  # checked by mypy against the protocol
    assert witness.anchor_type == "local_file"


def test_round_trip(anchor: LocalFileAnchor) -> None:
    ref = anchor.publish(ROOT, 1, 42)
    assert anchor.fetch(ref) == AnchorRecord(root=ROOT, from_seq=1, to_seq=42, anchored_at=NOW)
    assert anchor.fetch(ref).size == 42


def test_line_is_canonical_and_holds_only_hashes_and_seqs(
    anchor: LocalFileAnchor, path: Path
) -> None:
    ref = anchor.publish(ROOT, 5, 9)
    line = path.read_bytes()
    assert line == (
        b'{"anchored_at":"2026-12-17T10:00:00.123456Z","from_seq":5,'
        b'"root":"' + ROOT.encode() + b'","to_seq":9,"v":1}\n'
    )
    assert ref == hashlib.sha256(line.rstrip(b"\n")).hexdigest()


def test_publishing_appends_and_old_records_stay_readable(
    anchor: LocalFileAnchor, path: Path
) -> None:
    first = anchor.publish(ROOT, 1, 10)
    second = anchor.publish(OTHER_ROOT, 11, 20)
    assert first != second
    assert len(path.read_bytes().splitlines()) == 2
    assert anchor.fetch(first).root == ROOT
    assert anchor.fetch(second).root == OTHER_ROOT


def test_same_range_published_twice_gets_two_references(path: Path) -> None:
    times = iter([NOW, NOW + dt.timedelta(minutes=5)])
    anchor = LocalFileAnchor(path, clock=lambda: next(times))
    assert anchor.publish(ROOT, 1, 10) != anchor.publish(ROOT, 1, 10)


def test_survives_a_new_instance(anchor: LocalFileAnchor, path: Path) -> None:
    ref = anchor.publish(ROOT, 1, 3)
    assert LocalFileAnchor(path).fetch(ref).root == ROOT


def test_timestamp_is_stored_in_utc(path: Path) -> None:
    plus_two = dt.timezone(dt.timedelta(hours=2))
    anchor = LocalFileAnchor(path, clock=lambda: NOW.astimezone(plus_two))
    assert anchor.fetch(anchor.publish(ROOT, 1, 1)).anchored_at == NOW


def test_concurrent_publishes_from_threads_all_land(anchor: LocalFileAnchor, path: Path) -> None:
    refs: list[str] = []

    def publish(i: int) -> None:
        refs.append(anchor.publish(hashlib.sha256(str(i).encode()).hexdigest(), i, i))

    threads = [threading.Thread(target=publish, args=(i,)) for i in range(1, 41)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(path.read_bytes().splitlines()) == 40
    assert sorted(anchor.fetch(ref).from_seq for ref in refs) == list(range(1, 41))


class TestFetchFailures:
    def test_missing_file(self, anchor: LocalFileAnchor) -> None:
        with pytest.raises(AnchorNotFoundError, match="does not exist"):
            anchor.fetch("0" * 64)

    def test_unknown_reference(self, anchor: LocalFileAnchor) -> None:
        anchor.publish(ROOT, 1, 1)
        with pytest.raises(AnchorNotFoundError, match="no anchor"):
            anchor.fetch("0" * 64)

    def test_edited_line_is_no_longer_found(self, anchor: LocalFileAnchor, path: Path) -> None:
        # An insider who rewrote the log changes the anchored root to match it.
        ref = anchor.publish(ROOT, 1, 10)
        path.write_bytes(path.read_bytes().replace(ROOT.encode(), OTHER_ROOT.encode()))
        with pytest.raises(AnchorNotFoundError):
            anchor.fetch(ref)

    def test_deleted_line_is_not_found(self, anchor: LocalFileAnchor, path: Path) -> None:
        ref = anchor.publish(ROOT, 1, 10)
        path.write_bytes(b"")
        with pytest.raises(AnchorNotFoundError):
            anchor.fetch(ref)

    @pytest.mark.parametrize(
        "line",
        [
            b"not json",
            b"[]",
            b'{"v":1}',
            # pretty-printed rather than canonical
            b'{"anchored_at": "2026-12-17T10:00:00.123456Z", "from_seq": 1, '
            b'"root": "' + ROOT.encode() + b'", "to_seq": 1, "v": 1}',
            # version true rather than 1 (equal in Python)
            b'{"anchored_at":"2026-12-17T10:00:00.123456Z","from_seq":1,'
            b'"root":"' + ROOT.encode() + b'","to_seq":1,"v":true}',
            # float seq
            b'{"anchored_at":"2026-12-17T10:00:00.123456Z","from_seq":1.0,'
            b'"root":"' + ROOT.encode() + b'","to_seq":1,"v":1}',
            # range backwards
            b'{"anchored_at":"2026-12-17T10:00:00.123456Z","from_seq":5,'
            b'"root":"' + ROOT.encode() + b'","to_seq":4,"v":1}',
            # timestamp without microseconds
            b'{"anchored_at":"2026-12-17T10:00:00Z","from_seq":1,'
            b'"root":"' + ROOT.encode() + b'","to_seq":1,"v":1}',
            # an extra field
            b'{"anchored_at":"2026-12-17T10:00:00.123456Z","from_seq":1,"name":"alice",'
            b'"root":"' + ROOT.encode() + b'","to_seq":1,"v":1}',
        ],
    )
    def test_malformed_line_under_a_valid_reference(
        self, anchor: LocalFileAnchor, path: Path, line: bytes
    ) -> None:
        path.parent.mkdir(parents=True)
        path.write_bytes(line + b"\n")
        with pytest.raises(AnchorError) as caught:
            anchor.fetch(hashlib.sha256(line).hexdigest())
        assert not isinstance(caught.value, AnchorNotFoundError)


@pytest.mark.parametrize(
    ("root", "from_seq", "to_seq", "message"),
    [
        ("A" * 64, 1, 1, "root"),
        ("abc", 1, 1, "root"),
        (None, 1, 1, "root"),
        (ROOT, 0, 1, "from_seq"),
        (ROOT, True, 1, "from_seq"),
        (ROOT, 1, "2", "to_seq"),
        (ROOT, 3, 2, "below"),
    ],
)
def test_publish_rejects_bad_input_and_writes_nothing(
    anchor: LocalFileAnchor,
    path: Path,
    root: object,
    from_seq: object,
    to_seq: object,
    message: str,
) -> None:
    with pytest.raises(AnchorError, match=message):
        anchor.publish(root, from_seq, to_seq)  # type: ignore[arg-type]
    assert not path.exists()


def test_check_range_accepts_a_single_entry() -> None:
    check_range(ROOT, 7, 7)


def test_line_never_contains_newlines_or_payloads(anchor: LocalFileAnchor, path: Path) -> None:
    anchor.publish(ROOT, 1, 2)
    (line,) = path.read_bytes().splitlines()
    assert set(json.loads(line)) == {"v", "root", "from_seq", "to_seq", "anchored_at"}


# --- listing -------------------------------------------------------------------------


def test_is_listable(anchor: LocalFileAnchor) -> None:
    assert isinstance(anchor, ListableAnchor)


def test_records_lists_everything_oldest_first(anchor: LocalFileAnchor) -> None:
    first = anchor.publish(ROOT, 1, 10)
    second = anchor.publish(OTHER_ROOT, 11, 20)
    listed = list(anchor.records())
    assert [ref for ref, _ in listed] == [first, second]
    assert listed[0][1] == anchor.fetch(first)


def test_records_of_a_missing_file_is_empty(anchor: LocalFileAnchor) -> None:
    assert list(anchor.records()) == []


def test_records_reports_an_unreadable_line_and_carries_on(
    anchor: LocalFileAnchor, path: Path
) -> None:
    first = anchor.publish(ROOT, 1, 10)
    with path.open("ab") as file:
        file.write(b"garbage\n")
    last = anchor.publish(OTHER_ROOT, 11, 20)
    listed = list(anchor.records())
    assert [ref for ref, _ in listed] == [first, hashlib.sha256(b"garbage").hexdigest(), last]
    assert isinstance(listed[1][1], AnchorError)
    assert isinstance(listed[2][1], AnchorRecord)
