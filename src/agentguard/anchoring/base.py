"""What every anchor does: publish a root for a range of the log, and give it back later.

An anchor is a witness outside the database. We publish the Merkle root of audit entries
`from_seq`..`to_seq` to it and keep the reference it hands back. Later, the verifier asks
the witness (not our own tables, which an insider could edit) what was anchored under that
reference, recomputes the root from the log and compares.

The witness gives back the range as well as the root. A Merkle root does not pin how many
leaves it covers (see `core.merkle.verify_inclusion`), so the range has to come from the
same trusted place as the root.

Only hashes and sequence numbers are ever published: no payloads, no personal data.
"""

import datetime as dt
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_HASH = re.compile(r"[0-9a-f]{64}")


class AnchorError(Exception):
    """The anchor could not publish, or what it holds is unreadable or inconsistent."""


class AnchorNotFoundError(AnchorError):
    """The witness has no record under this reference."""


@dataclass(frozen=True)
class AnchorRecord:
    """What the witness holds for one anchor."""

    root: str  # Merkle root, 64 lowercase hex
    from_seq: int
    to_seq: int
    anchored_at: dt.datetime  # when the witness recorded it (UTC)

    @property
    def size(self) -> int:
        """How many entries the root covers: the tree size for inclusion proofs."""
        return self.to_seq - self.from_seq + 1


class Anchor(Protocol):
    """A witness for Merkle roots. Implementations: `LocalFileAnchor`, later RFC 3161."""

    anchor_type: str  # stored with each anchor, e.g. "local_file"

    def publish(self, root: str, from_seq: int, to_seq: int) -> str:
        """Record `root` for entries `from_seq`..`to_seq`; return a reference to it."""
        ...

    def fetch(self, anchor_ref: str) -> AnchorRecord:
        """What the witness holds under `anchor_ref`. Raises `AnchorNotFoundError` if
        nothing, `AnchorError` if it is unreadable."""
        ...


@runtime_checkable
class ListableAnchor(Anchor, Protocol):
    """A witness that can also list everything it holds.

    Our `anchors` table says which anchors to check, but an insider can delete its rows.
    A witness that can list its own records lets the verifier check every anchor ever
    published, whatever our tables say.
    """

    def records(self) -> Iterator[tuple[str, AnchorRecord | AnchorError]]:
        """Every record held, as (anchor_ref, record), oldest first. A record that cannot
        be read comes back as the error rather than stopping the listing."""
        ...


def check_range(root: str, from_seq: int, to_seq: int) -> None:
    """Raise `AnchorError` unless this is a well-formed root and a non-empty seq range."""
    if not isinstance(root, str) or not _HASH.fullmatch(root):
        raise AnchorError("root must be 64 lowercase hex characters")
    for name, value in (("from_seq", from_seq), ("to_seq", to_seq)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise AnchorError(f"{name} must be a positive integer")
    if to_seq < from_seq:
        raise AnchorError("to_seq must not be below from_seq")
