"""Merkle trees over ranges of audit entries, for external anchoring.

The hash chain proves the log was not changed in the middle, but someone who can rewrite
every row can recompute every hash. Anchoring fixes that: from time to time we publish a
single hash that commits to a range of entries to a witness outside our control. That
single hash is the root of a Merkle tree whose leaves are the entries' `entry_hash`es.

A Merkle tree rather than, say, hashing all the entry hashes together, because it gives
short inclusion proofs: about log2(n) hashes show that one entry is in an anchored range,
without handing over the other entries.

The construction is the one from RFC 9162 (Certificate Transparency v2, same as RFC 6962):

    leaf hash  = sha256(0x00 || leaf)
    node hash  = sha256(0x01 || left || right)
    root of n leaves (n > 1): split at k = the largest power of two below n,
                              node hash of (root of the first k, root of the rest)

The 0x00 / 0x01 prefixes keep leaves and inner nodes apart, so nobody can present an inner
node as if it were a leaf. Each leaf is the 32 raw bytes of an `entry_hash` (not its hex
text). An empty range has no root: there is nothing to anchor.

Hashes go in and come out as 64-character lowercase hex, like everywhere else in the log.
No I/O.
"""

import hashlib
import re
from collections.abc import Sequence

_HASH = re.compile(r"[0-9a-f]{64}")
_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"


class MerkleError(ValueError):
    """Raised when a root or proof cannot be computed from the given input."""


def merkle_root(entry_hashes: Sequence[str]) -> str:
    """The Merkle root over `entry_hashes`, in order. Raises `MerkleError` if empty."""
    leaves = _leaf_hashes(entry_hashes)
    return _root(leaves, 0, len(leaves)).hex()


def inclusion_proof(entry_hashes: Sequence[str], index: int) -> list[str]:
    """The audit path for the leaf at `index` (0-based): sibling hashes, bottom up."""
    leaves = _leaf_hashes(entry_hashes)
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(leaves):
        raise MerkleError(f"index must be between 0 and {len(leaves) - 1}")
    path: list[bytes] = []
    lo, hi = 0, len(leaves)
    # Walk down from the root, noting the sibling subtree we do not enter at each split.
    while hi - lo > 1:
        k = _split(hi - lo)
        if index < lo + k:
            path.append(_root(leaves, lo + k, hi))  # sibling is the right part
            hi = lo + k
        else:
            path.append(_root(leaves, lo, lo + k))  # sibling is the left part
            lo = lo + k
    path.reverse()  # collected top down; the proof is read bottom up
    return [node.hex() for node in path]


def verify_inclusion(
    entry_hash: str, index: int, tree_size: int, proof: Sequence[str], root: str
) -> bool:
    """True if `proof` shows `entry_hash` is leaf `index` of the tree of `tree_size` leaves
    whose root is `root`. Returns False for any malformed input; never raises.

    This is the verification algorithm of RFC 9162, section 2.1.3.2.

    The root does not pin the tree size: a proof can also verify for some other sizes
    with the same shape on the path (leaf 6 of 11 leaves checks out as leaf 6 of 16).
    So `tree_size` must come from the same trusted place as `root` (the anchor record),
    never from whoever hands over the proof.
    """
    if not all(isinstance(h, str) and _HASH.fullmatch(h) for h in (entry_hash, root, *proof)):
        return False
    for number in (index, tree_size):
        if isinstance(number, bool) or not isinstance(number, int):
            return False
    if not 0 <= index < tree_size:
        return False

    fn, sn = index, tree_size - 1  # our position, and the last position, at this level
    r = _hash_leaf(bytes.fromhex(entry_hash))
    for sibling_hex in proof:
        sibling = bytes.fromhex(sibling_hex)
        if sn == 0:
            return False  # more proof than the tree has levels
        if fn & 1 or fn == sn:
            # We are a right child, or the last node of a level with no right sibling:
            # the proof hash goes on the left.
            r = _hash_node(sibling, r)
            if not fn & 1:
                # Climb the levels where we were the lone last node (no sibling there).
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = _hash_node(r, sibling)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == bytes.fromhex(root)


def _leaf_hashes(entry_hashes: Sequence[str]) -> list[bytes]:
    if isinstance(entry_hashes, str):
        raise MerkleError("entry_hashes must be a sequence of hashes, not one string")
    if not entry_hashes:
        raise MerkleError("an empty range has no Merkle root")
    leaves = []
    for position, value in enumerate(entry_hashes):
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise MerkleError(f"entry hash at position {position} is not 64 lowercase hex")
        leaves.append(_hash_leaf(bytes.fromhex(value)))
    return leaves


def _root(leaf_hashes: Sequence[bytes], lo: int, hi: int) -> bytes:
    """Root of the subtree over leaf_hashes[lo:hi] (hi > lo)."""
    if hi - lo == 1:
        return leaf_hashes[lo]
    k = _split(hi - lo)
    return _hash_node(_root(leaf_hashes, lo, lo + k), _root(leaf_hashes, lo + k, hi))


def _split(n: int) -> int:
    """The largest power of two strictly below n (n > 1)."""
    return 1 << ((n - 1).bit_length() - 1)


def _hash_leaf(data: bytes) -> bytes:
    return hashlib.sha256(_LEAF_PREFIX + data).digest()


def _hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()
