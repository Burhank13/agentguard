"""Ed25519 signing and base64url encoding.

Keys and signatures are passed around as base64url text without padding (RFC 4648 §5),
so they fit in JSON, HTTP headers and database text columns. Sizes: private key (seed)
32 bytes, public key 32 bytes, signature 64 bytes.
"""

import base64
import binascii
import re
from dataclasses import dataclass, field

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

KEY_BYTES = 32
SIGNATURE_BYTES = 64

_B64URL_ALPHABET = re.compile(r"[A-Za-z0-9_-]*")


class CryptoError(ValueError):
    """Raised for malformed keys or encodings (never for a merely wrong signature)."""


@dataclass(frozen=True)
class KeyPair:
    public_key: str
    private_key: str = field(repr=False)  # keep the secret out of logs and tracebacks


def b64url_encode(data: bytes) -> str:
    """Encode bytes as base64url text without `=` padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    """Strictly decode unpadded base64url text.

    Rejects padding, characters outside the alphabet, and non-canonical encodings,
    so every byte string has exactly one accepted text form.
    """
    if not _B64URL_ALPHABET.fullmatch(text):
        raise CryptoError("invalid base64url: unexpected character or padding")
    try:
        data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except binascii.Error as exc:
        raise CryptoError(f"invalid base64url: {exc}") from exc
    if b64url_encode(data) != text:
        raise CryptoError("invalid base64url: non-canonical encoding")
    return data


def generate_keypair() -> KeyPair:
    """Create a new random Ed25519 key pair."""
    signing_key = SigningKey.generate()
    return KeyPair(
        public_key=b64url_encode(bytes(signing_key.verify_key)),
        private_key=b64url_encode(bytes(signing_key)),
    )


def public_key_from_private(private_key: str) -> str:
    """Derive the public key that belongs to a private key."""
    return b64url_encode(bytes(_signing_key(private_key).verify_key))


def sign(private_key: str, message: bytes) -> str:
    """Sign `message` and return the detached signature as base64url."""
    return b64url_encode(_signing_key(private_key).sign(message).signature)


def verify(public_key: str, message: bytes, signature: str) -> bool:
    """Return True only if `signature` is a valid signature of `message` by `public_key`.

    A wrong or malformed signature returns False. A malformed public key raises
    CryptoError, because keys come from our own records and should never be bad.
    """
    verify_key = _verify_key(public_key)
    try:
        signature_bytes = _decode_exact(signature, SIGNATURE_BYTES, "signature")
    except CryptoError:
        return False
    try:
        verify_key.verify(message, signature_bytes)
    except BadSignatureError:
        return False
    return True


def validate_public_key(public_key: str) -> None:
    """Raise CryptoError unless `public_key` is a well-formed Ed25519 public key."""
    _verify_key(public_key)


def _signing_key(private_key: str) -> SigningKey:
    return SigningKey(_decode_exact(private_key, KEY_BYTES, "private key"))


def _verify_key(public_key: str) -> VerifyKey:
    return VerifyKey(_decode_exact(public_key, KEY_BYTES, "public key"))


def _decode_exact(text: str, size: int, what: str) -> bytes:
    data = b64url_decode(text)
    if len(data) != size:
        raise CryptoError(f"{what} must be {size} bytes, got {len(data)}")
    return data
