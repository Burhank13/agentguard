"""Merkle tree: reference vectors, proofs for every leaf, and every kind of forged proof."""

import hashlib

import pytest

from agentguard.core.merkle import (
    MerkleError,
    _hash_leaf,
    _root,
    inclusion_proof,
    merkle_root,
    verify_inclusion,
)

# Reference vectors from the Certificate Transparency test suite (RFC 6962 trees, the same
# construction as RFC 9162): leaf data, and the root of the first n leaves for n = 1..8.
# These use arbitrary leaf bytes, so they go through the private helpers; the public
# functions always use 32-byte entry hashes as leaves.
RFC6962_LEAVES = [
    "",
    "00",
    "10",
    "2021",
    "3031",
    "40414243",
    "5051525354555657",
    "606162636465666768696a6b6c6d6e6f",
]
RFC6962_ROOTS = [
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "fac54203e7cc696cf0dfcb42c92a1d9dbaf70ad9e621f4bd8d98662f00e3c125",
    "aeb6bcfe274b70a14fb067a5e5578264db0fa9b51af5e0ba159158f329e06e77",
    "d37ee418976dd95753c1c73862b9398fa2a2cf9b4ff0fdfe8b30cd95209614b7",
    "4e3bbb1f7b478dcfe71fb631631519a3bca12c9aefca1612bfce4c13a86264d4",
    "76e67dadbcdf1e10e1b74ddc608abd2f98dfb16fbce75277b5232a127f2087ef",
    "ddb89be403809e325750d3d263cd78929c2942b7942a34b77e122c9594a74c8c",
    "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328",
]


def hashes(count: int) -> list[str]:
    """`count` distinct, valid entry hashes."""
    return [hashlib.sha256(f"entry {i}".encode()).hexdigest() for i in range(count)]


def naive_root(leaves: list[bytes]) -> bytes:
    """The RFC definition written as literally as possible, to check `_root` against."""
    if len(leaves) == 1:
        return leaves[0]
    k = 1
    while k * 2 < len(leaves):
        k *= 2
    return hashlib.sha256(b"\x01" + naive_root(leaves[:k]) + naive_root(leaves[k:])).digest()


@pytest.mark.parametrize("size", range(1, 9))
def test_rfc6962_reference_roots(size: int) -> None:
    leaves = [_hash_leaf(bytes.fromhex(data)) for data in RFC6962_LEAVES[:size]]
    assert _root(leaves, 0, size).hex() == RFC6962_ROOTS[size - 1]


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 8, 9, 31, 32, 33, 100])
def test_root_matches_the_literal_definition(size: int) -> None:
    entry_hashes = hashes(size)
    leaves = [_hash_leaf(bytes.fromhex(h)) for h in entry_hashes]
    assert merkle_root(entry_hashes) == naive_root(leaves).hex()


def test_single_entry_root_is_its_leaf_hash() -> None:
    (only,) = hashes(1)
    assert merkle_root([only]) == hashlib.sha256(b"\x00" + bytes.fromhex(only)).hexdigest()


def test_leaf_is_the_raw_bytes_not_the_hex_text() -> None:
    (only,) = hashes(1)
    assert merkle_root([only]) != hashlib.sha256(b"\x00" + only.encode()).hexdigest()


def test_order_matters() -> None:
    a, b = hashes(2)
    assert merkle_root([a, b]) != merkle_root([b, a])


def test_every_entry_changes_the_root() -> None:
    entry_hashes = hashes(13)
    root = merkle_root(entry_hashes)
    for i in range(len(entry_hashes)):
        changed = list(entry_hashes)
        changed[i] = hashlib.sha256(b"tampered").hexdigest()
        assert merkle_root(changed) != root


def test_dropping_the_last_entry_changes_the_root() -> None:
    entry_hashes = hashes(8)
    assert merkle_root(entry_hashes[:-1]) != merkle_root(entry_hashes)


def test_inner_node_cannot_pose_as_a_leaf() -> None:
    # Without the 0x00/0x01 prefixes, the two children's hash would be a valid leaf
    # standing for a whole subtree. With them, the one-leaf tree has a different root.
    a, b = hashes(2)
    two_leaf_root = merkle_root([a, b])
    assert merkle_root([two_leaf_root]) != two_leaf_root


def test_empty_range_has_no_root() -> None:
    with pytest.raises(MerkleError, match="empty"):
        merkle_root([])


@pytest.mark.parametrize(
    "bad",
    ["", "ab", "A" * 64, "g" * 64, "0" * 63, "0" * 65, 123, None, b"0" * 64],
)
def test_malformed_entry_hash_is_rejected(bad: object) -> None:
    good = hashes(3)
    with pytest.raises(MerkleError, match="position 1"):
        merkle_root([good[0], bad, good[2]])  # type: ignore[list-item]


def test_a_single_string_is_not_a_sequence_of_hashes() -> None:
    with pytest.raises(MerkleError, match="not one string"):
        merkle_root("0" * 64)


def test_every_proof_verifies_for_sizes_1_to_64() -> None:
    for size in range(1, 65):
        entry_hashes = hashes(size)
        root = merkle_root(entry_hashes)
        for index, entry in enumerate(entry_hashes):
            proof = inclusion_proof(entry_hashes, index)
            assert len(proof) <= (size - 1).bit_length()  # about log2(n) hashes
            assert verify_inclusion(entry, index, size, proof, root), (size, index)


def test_single_entry_proof_is_empty() -> None:
    (only,) = hashes(1)
    assert inclusion_proof([only], 0) == []
    assert verify_inclusion(only, 0, 1, [], merkle_root([only]))


@pytest.mark.parametrize("index", [-1, 5, True, "0", 1.0])
def test_proof_index_out_of_range_is_rejected(index: object) -> None:
    with pytest.raises(MerkleError, match="index"):
        inclusion_proof(hashes(5), index)  # type: ignore[arg-type]


class TestForgedProofs:
    """Every way of changing a valid proof's inputs makes it fail."""

    SIZE = 11
    INDEX = 6

    def setup_method(self) -> None:
        self.entry_hashes = hashes(self.SIZE)
        self.entry = self.entry_hashes[self.INDEX]
        self.root = merkle_root(self.entry_hashes)
        self.proof = inclusion_proof(self.entry_hashes, self.INDEX)

    def test_valid_proof_verifies(self) -> None:
        assert verify_inclusion(self.entry, self.INDEX, self.SIZE, self.proof, self.root)

    def test_other_entry(self) -> None:
        other = hashlib.sha256(b"not in the tree").hexdigest()
        assert not verify_inclusion(other, self.INDEX, self.SIZE, self.proof, self.root)

    def test_neighbouring_entry_with_this_proof(self) -> None:
        neighbour = self.entry_hashes[self.INDEX + 1]
        assert not verify_inclusion(neighbour, self.INDEX, self.SIZE, self.proof, self.root)

    @pytest.mark.parametrize("index", [0, 5, 7, 10])
    def test_other_index(self, index: int) -> None:
        assert not verify_inclusion(self.entry, index, self.SIZE, self.proof, self.root)

    @pytest.mark.parametrize("size", [7, 8, 17, 32])
    def test_other_tree_size(self, size: int) -> None:
        assert not verify_inclusion(self.entry, self.INDEX, size, self.proof, self.root)

    @pytest.mark.parametrize("size", [9, 10, 12, 16])
    def test_root_does_not_pin_the_tree_size(self, size: int) -> None:
        # Leaf 6 sits in the left 8-leaf half of trees of 9 to 16 leaves, and the right
        # half is one hash in the proof whatever its size, so these sizes verify too.
        # This is how RFC 9162 works: the size is authenticated by whatever is published
        # with the root (for us, the anchor's from_seq and to_seq), never by the proof.
        assert verify_inclusion(self.entry, self.INDEX, size, self.proof, self.root)

    def test_each_path_hash_changed(self) -> None:
        for i in range(len(self.proof)):
            forged = list(self.proof)
            forged[i] = hashlib.sha256(b"forged").hexdigest()
            assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, forged, self.root)

    def test_path_too_short(self) -> None:
        short = self.proof[:-1]
        assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, short, self.root)

    def test_path_too_long(self) -> None:
        long = [*self.proof, self.root]
        assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, long, self.root)

    def test_path_reordered(self) -> None:
        reordered = list(reversed(self.proof))
        assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, reordered, self.root)

    def test_other_root(self) -> None:
        other_root = merkle_root(hashes(self.SIZE + 1))
        assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, self.proof, other_root)

    @pytest.mark.parametrize(
        ("entry", "index", "size", "root"),
        [
            ("A" * 64, 6, 11, None),  # uppercase hex
            (None, 6, 11, None),  # not a string
            ("ok", -1, 11, None),  # negative index
            ("ok", 11, 11, None),  # index == size
            ("ok", 6, 0, None),  # empty tree
            ("ok", True, 11, None),  # bool is not an index
            ("ok", 6, 11.0, None),  # float size
            ("ok", 6, 11, "nothex"),  # malformed root
        ],
    )
    def test_malformed_input_returns_false(
        self, entry: object, index: object, size: object, root: object
    ) -> None:
        entry = self.entry if entry == "ok" else entry
        root = self.root if root is None else root
        assert not verify_inclusion(entry, index, size, self.proof, root)  # type: ignore[arg-type]

    def test_malformed_path_element_returns_false(self) -> None:
        bad = [*self.proof[:-1], "zz"]
        assert not verify_inclusion(self.entry, self.INDEX, self.SIZE, bad, self.root)
