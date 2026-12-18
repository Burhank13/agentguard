"""Hash chain: building entries, a long valid chain, and every kind of tampering."""

import dataclasses
import datetime as dt
import hashlib

import pytest

from agentguard.core.canonical import canonical_json
from agentguard.core.hashchain import (
    GENESIS_HASH,
    AuditEntry,
    BreakReason,
    ChainError,
    build_entry,
    entry_hash,
    format_timestamp,
    payload_hash,
    verify_chain,
)

START = dt.datetime(2026, 12, 7, 9, 30, 0, 123456, tzinfo=dt.UTC)


def make_chain(length: int) -> list[AuditEntry]:
    entries: list[AuditEntry] = []
    previous: AuditEntry | None = None
    for i in range(length):
        previous = build_entry(
            previous,
            START + dt.timedelta(seconds=i),
            "action.decided",
            "gateway",
            {"index": i, "merchant": "trains.example", "amount_minor": 100 * i},
        )
        entries.append(previous)
    return entries


def tamper(entries: list[AuditEntry], seq: int, **changes: object) -> list[AuditEntry]:
    """Copy of the chain with one entry's stored fields replaced (as a DB edit would)."""
    return [dataclasses.replace(e, **changes) if e.seq == seq else e for e in entries]  # type: ignore[arg-type]


# --- building entries --------------------------------------------------------------


def test_first_entry_points_at_genesis() -> None:
    first = build_entry(None, START, "principal.registered", "cli", {"name": "Ada"})
    assert first.seq == 1
    assert first.prev_hash == GENESIS_HASH == "0" * 64


def test_next_entry_links_to_previous() -> None:
    first, second = make_chain(2)
    assert second.seq == 2
    assert second.prev_hash == first.entry_hash


def test_payload_is_stored_as_canonical_json_and_hashed() -> None:
    entry = build_entry(None, START, "x", "cli", {"b": 1, "a": "é"})
    assert entry.payload_json == '{"a":"\\u00e9","b":1}'
    assert entry.payload_hash == hashlib.sha256(canonical_json({"b": 1, "a": "é"})).hexdigest()
    assert entry.payload_hash == payload_hash({"a": "é", "b": 1})


def test_entry_hash_is_sha256_of_the_documented_line() -> None:
    p_hash = "ab" * 32
    line = f"AGENTGUARD-AUDIT-V1|{GENESIS_HASH}|1|2026-12-07T09:30:00.123456Z|x.y|cli|{p_hash}"
    expected = hashlib.sha256(line.encode("ascii")).hexdigest()
    assert entry_hash(GENESIS_HASH, 1, START, "x.y", "cli", p_hash) == expected


def test_timestamp_keeps_microseconds_and_converts_to_utc() -> None:
    plus_two = dt.timezone(dt.timedelta(hours=2))
    assert format_timestamp(START.astimezone(plus_two)) == "2026-12-07T09:30:00.123456Z"
    assert format_timestamp(START.replace(microsecond=0)) == "2026-12-07T09:30:00.000000Z"


def test_float_payload_rejected() -> None:
    with pytest.raises(ValueError):
        build_entry(None, START, "x", "cli", {"amount": 1.5})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prev_hash", "0" * 63),
        ("prev_hash", "A" * 64),  # uppercase hex is not the canonical form
        ("payload_hash", "z" * 64),
        ("seq", 0),
        ("seq", -1),
        ("seq", True),
        ("created_at", dt.datetime(2026, 12, 7)),  # naive
        ("event_type", ""),
        ("event_type", "Action"),
        ("event_type", "a|b"),
        ("actor", ""),
        ("actor", "two words"),
        ("actor", "a|b"),
        ("actor", "x" * 201),
    ],
)
def test_malformed_fields_rejected(field: str, value: object) -> None:
    args: dict[str, object] = {
        "prev_hash": GENESIS_HASH,
        "seq": 1,
        "created_at": START,
        "event_type": "x",
        "actor": "cli",
        "payload_hash": "ab" * 32,
    }
    args[field] = value
    with pytest.raises(ChainError):
        entry_hash(**args)  # type: ignore[arg-type]


# --- verifying a clean chain -------------------------------------------------------


def test_empty_chain_is_valid() -> None:
    result = verify_chain([])
    assert result.ok
    assert (result.entries_checked, result.last_seq, result.last_hash) == (0, 0, GENESIS_HASH)


def test_chain_of_1000_entries_verifies() -> None:
    entries = make_chain(1000)
    result = verify_chain(entries)
    assert result.ok
    assert result.entries_checked == 1000
    assert result.last_seq == 1000
    assert result.last_hash == entries[-1].entry_hash


def test_verify_accepts_a_generator() -> None:
    assert verify_chain(e for e in make_chain(5)).ok


# --- tampering ---------------------------------------------------------------------


def test_changed_payload_reported_at_that_seq() -> None:
    entries = tamper(make_chain(1000), 500, payload_json='{"amount_minor":1}')
    result = verify_chain(entries)
    assert result.problem is not None
    assert result.problem.seq == 500
    assert result.problem.reason is BreakReason.PAYLOAD_HASH_MISMATCH
    assert result.entries_checked == 499


def test_changed_payload_with_recomputed_payload_hash_still_caught() -> None:
    new_payload = '{"amount_minor":1}'
    new_hash = hashlib.sha256(new_payload.encode()).hexdigest()
    entries = tamper(make_chain(10), 4, payload_json=new_payload, payload_hash=new_hash)
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (4, BreakReason.ENTRY_HASH_MISMATCH)


def test_fully_rehashed_entry_breaks_the_next_link() -> None:
    """An attacker who recomputes one entry's hashes still breaks the entry after it."""
    entries = make_chain(10)
    forged = build_entry(entries[2], entries[3].created_at, "action.decided", "gateway", {})
    entries[3] = forged
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (5, BreakReason.PREV_HASH_MISMATCH)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("event_type", "action.approved"),
        ("actor", "operator"),
        ("created_at", START + dt.timedelta(days=1)),
    ],
)
def test_changed_field_reported_at_that_seq(field: str, value: object) -> None:
    entries = tamper(make_chain(10), 7, **{field: value})
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (7, BreakReason.ENTRY_HASH_MISMATCH)


def test_deleted_entry_detected_as_gap() -> None:
    entries = [e for e in make_chain(10) if e.seq != 6]
    result = verify_chain(entries)
    assert result.problem is not None
    assert (result.problem.seq, result.problem.reason) == (6, BreakReason.SEQ_GAP)
    assert result.last_seq == 5


def test_deleted_first_entry_detected() -> None:
    problem = verify_chain(make_chain(3)[1:]).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (1, BreakReason.SEQ_GAP)


def test_renumbered_entries_after_delete_still_caught() -> None:
    """Closing the gap by renumbering breaks the link instead."""
    entries = [e for e in make_chain(10) if e.seq != 6]
    entries = [dataclasses.replace(e, seq=e.seq - 1) if e.seq > 6 else e for e in entries]
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (6, BreakReason.PREV_HASH_MISMATCH)


def test_swapped_entries_detected() -> None:
    entries = make_chain(10)
    entries[3], entries[4] = entries[4], entries[3]
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (4, BreakReason.SEQ_GAP)


def test_malformed_stored_field_reported_not_raised() -> None:
    entries = tamper(make_chain(3), 2, actor="has space")
    problem = verify_chain(entries).problem
    assert problem is not None
    assert (problem.seq, problem.reason) == (2, BreakReason.MALFORMED)


def test_truncated_tail_is_not_detectable_by_the_chain_alone() -> None:
    """Documented limit: dropping the newest entries leaves a valid chain (Phase 6 fixes)."""
    assert verify_chain(make_chain(10)[:7]).ok


# --- checking a range that starts after seq 1 ----------------------------------------


def test_range_after_an_entry_verifies() -> None:
    entries = make_chain(10)
    result = verify_chain(entries[4:], after=entries[3])
    assert result.ok
    assert (result.entries_checked, result.last_seq) == (6, 10)
    assert result.last_hash == entries[-1].entry_hash


def test_range_must_start_right_after() -> None:
    entries = make_chain(10)
    result = verify_chain(entries[5:], after=entries[3])
    assert result.problem is not None
    assert (result.problem.seq, result.problem.reason) == (5, BreakReason.SEQ_GAP)


def test_range_must_link_to_the_entry_before() -> None:
    entries = make_chain(10)
    other = make_chain(4)[3]  # same seq, different history
    other = dataclasses.replace(other, entry_hash="e" * 64)
    result = verify_chain(entries[4:], after=other)
    assert result.problem is not None
    assert (result.problem.seq, result.problem.reason) == (5, BreakReason.PREV_HASH_MISMATCH)


def test_empty_range_after_an_entry_is_ok() -> None:
    entries = make_chain(3)
    result = verify_chain([], after=entries[2])
    assert result.ok
    assert (result.entries_checked, result.last_seq) == (0, 3)
