"""The hash chain that makes the audit log tamper-evident.

Every audit entry stores the hash of the entry before it. Each entry's own hash covers
that previous hash and all of its own fields, written as one line of text:

    AGENTGUARD-AUDIT-V1|<prev_hash>|<seq>|<created_at>|<event_type>|<actor>|<payload_hash>

so changing, inserting or removing an entry in the middle breaks every link after it.
The first entry points at GENESIS_HASH (64 zeros). Every field is validated so that none
can contain `|`, which keeps the line unambiguous.

What the chain cannot show on its own: removing the newest entries leaves a shorter chain
that is still valid, and someone who can rewrite every row can recompute every hash.
External anchoring (Phase 6) covers both.

No I/O and no clock: the writer and the verifier pass everything in.
"""

import datetime as dt
import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from agentguard.core.canonical import JsonValue, canonical_json

SCHEME = "AGENTGUARD-AUDIT-V1"
GENESIS_HASH = "0" * 64
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

_HASH = re.compile(r"[0-9a-f]{64}")
_EVENT_TYPE = re.compile(r"[a-z][a-z0-9_.]{0,63}")  # e.g. "delegation.issued"
_ACTOR = re.compile(r"[\x21-\x7b\x7d\x7e]{1,200}")  # printable ASCII, no space, no "|"


class ChainError(ValueError):
    """Raised when a field cannot go into an entry hash."""


class BreakReason(StrEnum):
    """Why the chain is broken at a given entry."""

    SEQ_GAP = "SEQ_GAP"  # an entry is missing (or seq numbers were changed)
    PREV_HASH_MISMATCH = "PREV_HASH_MISMATCH"  # the link to the previous entry is broken
    PAYLOAD_HASH_MISMATCH = "PAYLOAD_HASH_MISMATCH"  # the payload was changed
    ENTRY_HASH_MISMATCH = "ENTRY_HASH_MISMATCH"  # another field was changed
    MALFORMED = "MALFORMED"  # a stored field is not even in a valid form


@dataclass(frozen=True)
class AuditEntry:
    """One row of the audit log, exactly as stored."""

    seq: int
    created_at: dt.datetime
    event_type: str
    actor: str
    payload_json: str  # canonical JSON text; its hash is payload_hash
    payload_hash: str
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class ChainBreak:
    seq: int
    reason: BreakReason
    detail: str


@dataclass(frozen=True)
class ChainResult:
    """Outcome of walking the chain: how far it got, and the first break if any."""

    entries_checked: int
    last_seq: int  # 0 when the log is empty
    last_hash: str  # GENESIS_HASH when the log is empty
    problem: ChainBreak | None

    @property
    def ok(self) -> bool:
        return self.problem is None


def format_timestamp(moment: dt.datetime) -> str:
    """UTC with microseconds and a `Z` suffix: the only form that goes into a hash."""
    if moment.tzinfo is None:
        raise ChainError("created_at must be timezone-aware")
    return moment.astimezone(dt.UTC).strftime(TIMESTAMP_FORMAT)


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload_hash(payload: JsonValue) -> str:
    """sha256 of the canonical JSON bytes of `payload`, as lowercase hex."""
    return hash_bytes(canonical_json(payload))


def entry_hash(
    prev_hash: str,
    seq: int,
    created_at: dt.datetime,
    event_type: str,
    actor: str,
    payload_hash: str,
) -> str:
    """The hash of one entry. Raises `ChainError` if any field is malformed."""
    for name, value in (("prev_hash", prev_hash), ("payload_hash", payload_hash)):
        if not _HASH.fullmatch(value):
            raise ChainError(f"{name} must be 64 lowercase hex characters")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise ChainError("seq must be a positive integer")
    if not _EVENT_TYPE.fullmatch(event_type):
        raise ChainError("event_type must be lowercase letters, digits, '_' or '.'")
    if not _ACTOR.fullmatch(actor):
        raise ChainError("actor must be 1-200 printable ASCII characters without spaces or |")
    fields = (
        SCHEME,
        prev_hash,
        str(seq),
        format_timestamp(created_at),
        event_type,
        actor,
        payload_hash,
    )
    return hash_bytes("|".join(fields).encode("ascii"))


def build_entry(
    previous: AuditEntry | None,
    created_at: dt.datetime,
    event_type: str,
    actor: str,
    payload: JsonValue,
) -> AuditEntry:
    """The entry that comes after `previous` (or the first entry, if None)."""
    seq = previous.seq + 1 if previous else 1
    prev_hash = previous.entry_hash if previous else GENESIS_HASH
    payload_json = canonical_json(payload).decode("ascii")  # canonical JSON is ASCII-only
    p_hash = hash_bytes(payload_json.encode("ascii"))
    return AuditEntry(
        seq=seq,
        created_at=created_at,
        event_type=event_type,
        actor=actor,
        payload_json=payload_json,
        payload_hash=p_hash,
        prev_hash=prev_hash,
        entry_hash=entry_hash(prev_hash, seq, created_at, event_type, actor, p_hash),
    )


def verify_chain(entries: Iterable[AuditEntry], *, after: AuditEntry | None = None) -> ChainResult:
    """Walk the entries (in seq order) and report the first break.

    By default the walk starts at seq 1. With `after`, it checks only the entries that
    follow `after`, which is taken as given (its own hash is not recomputed): the first
    entry must be `after.seq + 1` and link to `after.entry_hash`.

    Every stored hash is recomputed rather than trusted. The walk stops at the first
    break: after it, every later link is suspect anyway.
    """
    count = 0
    last_seq = after.seq if after else 0
    last_hash = after.entry_hash if after else GENESIS_HASH

    def broken(seq: int, reason: BreakReason, detail: str) -> ChainResult:
        return ChainResult(count, last_seq, last_hash, ChainBreak(seq, reason, detail))

    for entry in entries:
        expected_seq = last_seq + 1
        if entry.seq != expected_seq:
            return broken(
                expected_seq,
                BreakReason.SEQ_GAP,
                f"expected seq {expected_seq}, next entry found is seq {entry.seq}",
            )
        if entry.prev_hash != last_hash:
            return broken(
                entry.seq,
                BreakReason.PREV_HASH_MISMATCH,
                f"prev_hash does not match the hash of seq {last_seq}",
            )
        if hash_bytes(entry.payload_json.encode("utf-8")) != entry.payload_hash:
            return broken(
                entry.seq, BreakReason.PAYLOAD_HASH_MISMATCH, "payload does not match its hash"
            )
        try:
            recomputed = entry_hash(
                entry.prev_hash,
                entry.seq,
                entry.created_at,
                entry.event_type,
                entry.actor,
                entry.payload_hash,
            )
        except ChainError as exc:
            return broken(entry.seq, BreakReason.MALFORMED, str(exc))
        if recomputed != entry.entry_hash:
            return broken(
                entry.seq, BreakReason.ENTRY_HASH_MISMATCH, "entry fields do not match its hash"
            )
        count += 1
        last_seq = entry.seq
        last_hash = entry.entry_hash
    return ChainResult(count, last_seq, last_hash, None)
