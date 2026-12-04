import pytest

from agentguard.core.crypto import (
    KEY_BYTES,
    SIGNATURE_BYTES,
    CryptoError,
    b64url_decode,
    b64url_encode,
    generate_keypair,
    public_key_from_private,
    sign,
    validate_public_key,
    verify,
)

# RFC 8032 section 7.1, "TEST 1": the official Ed25519 test vector (empty message).
RFC_PRIVATE = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
RFC_PUBLIC = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
RFC_SIGNATURE = bytes.fromhex(
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
)


# --- base64url -------------------------------------------------------------


@pytest.mark.parametrize("length", range(10))
def test_b64url_round_trip(length: int) -> None:
    data = bytes(range(length))
    assert b64url_decode(b64url_encode(data)) == data


def test_b64url_is_url_safe_and_unpadded() -> None:
    # Standard base64 of these bytes is "+/8=", which is unsafe in URLs and padded.
    assert b64url_encode(b"\xfb\xff") == "-_8"


@pytest.mark.parametrize(
    "text",
    ["-_8=", "+/8", "ab c", "é", "A", "AB"],
    ids=[
        "padding",
        "standard-alphabet",
        "space",
        "non-ascii",
        "impossible-length",
        "non-canonical",
    ],
)
def test_b64url_decode_rejects_malformed(text: str) -> None:
    with pytest.raises(CryptoError, match="invalid base64url"):
        b64url_decode(text)


# --- keys ------------------------------------------------------------------


def test_generated_keys_have_correct_sizes() -> None:
    pair = generate_keypair()
    assert len(b64url_decode(pair.public_key)) == KEY_BYTES
    assert len(b64url_decode(pair.private_key)) == KEY_BYTES


def test_generated_keys_are_unique() -> None:
    assert generate_keypair().private_key != generate_keypair().private_key


def test_public_key_derived_from_private_matches() -> None:
    pair = generate_keypair()
    assert public_key_from_private(pair.private_key) == pair.public_key


def test_keypair_repr_hides_private_key() -> None:
    pair = generate_keypair()
    assert pair.private_key not in repr(pair)
    assert pair.public_key in repr(pair)


def test_validate_public_key_accepts_good_key() -> None:
    validate_public_key(generate_keypair().public_key)


@pytest.mark.parametrize(
    "bad_key",
    [b64url_encode(b"\x00" * 31), b64url_encode(b"\x00" * 33), "not a key!", ""],
    ids=["too-short", "too-long", "bad-characters", "empty"],
)
def test_malformed_public_key_raises(bad_key: str) -> None:
    with pytest.raises(CryptoError):
        validate_public_key(bad_key)
    with pytest.raises(CryptoError):
        verify(bad_key, b"msg", sign(generate_keypair().private_key, b"msg"))


def test_malformed_private_key_raises() -> None:
    with pytest.raises(CryptoError, match="private key must be 32 bytes"):
        sign(b64url_encode(b"\x00" * 16), b"msg")


# --- sign / verify ---------------------------------------------------------


def test_rfc8032_test_vector() -> None:
    private_key = b64url_encode(RFC_PRIVATE)
    public_key = b64url_encode(RFC_PUBLIC)
    assert public_key_from_private(private_key) == public_key
    assert sign(private_key, b"") == b64url_encode(RFC_SIGNATURE)
    assert verify(public_key, b"", b64url_encode(RFC_SIGNATURE))


def test_sign_then_verify() -> None:
    pair = generate_keypair()
    signature = sign(pair.private_key, b"pay 500 USD to rail.example")
    assert len(b64url_decode(signature)) == SIGNATURE_BYTES
    assert verify(pair.public_key, b"pay 500 USD to rail.example", signature)


def test_altered_message_fails() -> None:
    pair = generate_keypair()
    signature = sign(pair.private_key, b"pay 500 USD to rail.example")
    assert not verify(pair.public_key, b"pay 50000 USD to rail.example", signature)


def test_wrong_public_key_fails() -> None:
    signer, other = generate_keypair(), generate_keypair()
    signature = sign(signer.private_key, b"msg")
    assert not verify(other.public_key, b"msg", signature)


def test_flipped_bit_in_signature_fails() -> None:
    pair = generate_keypair()
    raw = bytearray(b64url_decode(sign(pair.private_key, b"msg")))
    raw[0] ^= 0x01
    assert not verify(pair.public_key, b"msg", b64url_encode(bytes(raw)))


@pytest.mark.parametrize(
    "bad_signature",
    ["", "!!!", b64url_encode(b"\x00" * 63), b64url_encode(b"\x00" * 64)],
    ids=["empty", "bad-characters", "too-short", "all-zero"],
)
def test_malformed_or_bogus_signature_returns_false(bad_signature: str) -> None:
    assert not verify(generate_keypair().public_key, b"msg", bad_signature)
