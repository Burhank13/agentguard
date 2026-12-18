"""TimestampAnchor: RFC 3161 timestamps from a Time-Stamp Authority (TSA).

To anchor a range we ask a TSA to sign the time together with a digest of this statement:

    {"from_seq":1,"root":"<hex>","to_seq":42,"type":"agentguard.audit_anchor","v":1}

Only the SHA-256 digest of the statement (and a random nonce) is sent: no log entry, no
payload, nothing personal. The TSA answers with a signed token.

The reference we keep is the token itself, as one line of canonical JSON:

    {"from_seq":1,"root":"<hex>","to_seq":42,"tsr":"<base64 TimeStampResp>","v":1}

so any copy of it can be checked offline, by anyone, against the TSA's CA certificate:
our `anchors` row, the token file (ANCHOR_TOKEN_FILE), or a copy kept somewhere else.
Whoever controls our database can delete tokens but cannot make one for a root of their
choosing dated in the past: only the TSA can sign, and it signs its own clock's time.
`anchored_at` is that time (the token's genTime), not ours.

What remains is deletion: an insider who rebuilds the log, deletes our anchors rows and
their events, and also deletes every copy of the tokens leaves nothing to compare with.
The token file defends against that only if it lives where they cannot reach (separately
administered or write-once storage), or is copied there.

Verification uses `rfc3161-client` (Trail of Bits): the CMS signature, the chain to the
configured CA certificates, the timeStamping key usage and the message digest. The chain
is checked as of genTime, so tokens stay valid after the TSA's certificate expires.
"""

import base64
import binascii
import datetime as dt
import json
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from cryptography import x509
from rfc3161_client import (
    HashAlgorithm,
    TimestampRequestBuilder,
    TimeStampResponse,
    VerificationError,
    VerifierBuilder,
    decode_timestamp_response,
)

from agentguard.anchoring.base import AnchorError, AnchorRecord, check_range
from agentguard.core.canonical import CanonicalJSONError, canonical_json

FORMAT_VERSION = 1
STATEMENT_TYPE = "agentguard.audit_anchor"
MAX_REF_LENGTH = 100_000  # the anchors.anchor_ref CHECK (migration 0009)
MAX_RESPONSE_BYTES = 64 * 1024  # a token with its certificates is a few KB
TIMEOUT_SECONDS = 20
_KEYS = {"v", "root", "from_seq", "to_seq", "tsr"}

# POSTs a TimeStampReq to the TSA and returns the response body. Raises AnchorError.
Send = Callable[[str, bytes], bytes]


def urllib_send(url: str, body: bytes) -> bytes:
    request = urllib.request.Request(  # noqa: S310 (the scheme is checked in __init__)
        url,
        data=body,
        headers={
            "Content-Type": "application/timestamp-query",
            "Accept": "application/timestamp-reply",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
            data: bytes = response.read(MAX_RESPONSE_BYTES + 1)
    except (urllib.error.URLError, OSError) as exc:  # HTTPError is a URLError
        raise AnchorError(f"the TSA at {url} did not answer: {exc}") from None
    if len(data) > MAX_RESPONSE_BYTES:
        raise AnchorError(f"the TSA at {url} sent more than {MAX_RESPONSE_BYTES} bytes")
    return data


def statement(root: str, from_seq: int, to_seq: int) -> bytes:
    """The bytes whose digest the TSA signs."""
    return canonical_json(
        {
            "type": STATEMENT_TYPE,
            "v": FORMAT_VERSION,
            "root": root,
            "from_seq": from_seq,
            "to_seq": to_seq,
        }
    )


def load_certificates(path: Path | str) -> list[x509.Certificate]:
    """The trusted CA certificates (PEM) that tokens must chain to."""
    try:
        return x509.load_pem_x509_certificates(Path(path).read_bytes())
    except OSError as exc:
        raise AnchorError(f"cannot read TSA certificates from {path}: {exc.strerror}") from None
    except ValueError:
        raise AnchorError(f"{path} does not contain PEM certificates") from None


class TimestampAnchor:
    anchor_type = "rfc3161"

    def __init__(
        self,
        tsa_url: str,
        roots: Sequence[x509.Certificate],
        token_file: Path | str,
        *,
        send: Send = urllib_send,
        nonce: bool = True,
    ) -> None:
        parts = urlsplit(tsa_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise AnchorError(f"TSA URL must be http(s)://host/...: {tsa_url!r}")
        if not roots:
            raise AnchorError("at least one trusted TSA CA certificate is needed")
        self.tsa_url = tsa_url
        self.token_file = Path(token_file)
        self._roots = list(roots)
        self._send = send
        self._nonce = nonce
        self._lock = threading.Lock()

    def publish(self, root: str, from_seq: int, to_seq: int) -> str:
        check_range(root, from_seq, to_seq)
        message = statement(root, from_seq, to_seq)
        request = (
            TimestampRequestBuilder()
            .data(message)  # hashed here: only the digest is sent
            .hash_algorithm(HashAlgorithm.SHA256)
            .nonce(nonce=self._nonce)
            .build()
        )
        response = _decode(self._send(self.tsa_url, request.as_bytes()))
        # With our nonce, so an old answer replayed to us is refused.
        self._verify(response, message, nonce=request.nonce)
        tsr = base64.b64encode(response.as_bytes()).decode("ascii")
        ref = _token_line(root, from_seq, to_seq, tsr)
        if len(ref) > MAX_REF_LENGTH:
            raise AnchorError(f"the TSA's token is too large to store ({len(ref)} characters)")
        with self._lock:
            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            with self.token_file.open("ab") as file:  # append only, never truncate
                file.write(ref.encode("ascii") + b"\n")
                file.flush()
                os.fsync(file.fileno())
        return ref

    def fetch(self, anchor_ref: str) -> AnchorRecord:
        """The reference is the token: check it offline. Raises AnchorError if it does not
        verify."""
        try:
            line = anchor_ref.encode("ascii")
        except UnicodeEncodeError:
            raise AnchorError("token is not ASCII") from None
        return self._parse(line)

    def records(self) -> Iterator[tuple[str, AnchorRecord | AnchorError]]:
        """Every token in the token file, oldest first. A missing file holds nothing."""
        try:
            lines = self.token_file.read_bytes().splitlines()
        except FileNotFoundError:
            return
        for line in lines:
            ref = line.decode("ascii", errors="replace")
            try:
                yield ref, self._parse(line)
            except AnchorError as exc:
                yield ref, exc

    def _parse(self, line: bytes) -> AnchorRecord:
        try:
            data = json.loads(line)
        except ValueError:
            raise AnchorError("token line is not JSON") from None
        if not isinstance(data, dict) or set(data) != _KEYS:
            raise AnchorError("token line does not have the expected fields")
        if type(data["v"]) is not int or data["v"] != FORMAT_VERSION:  # True == 1 in Python
            raise AnchorError(f"unknown token format version {data['v']!r}")
        try:
            exact = canonical_json(data) == line
        except CanonicalJSONError:
            exact = False
        if not exact:
            raise AnchorError("token line is not in canonical form")
        root, from_seq, to_seq, tsr = data["root"], data["from_seq"], data["to_seq"], data["tsr"]
        check_range(root, from_seq, to_seq)
        if not isinstance(tsr, str):
            raise AnchorError("token is not base64 text")
        try:
            der = base64.b64decode(tsr, validate=True)
        except (binascii.Error, ValueError):
            raise AnchorError("token is not valid base64") from None
        response = _decode(der)
        self._verify(response, statement(root, from_seq, to_seq), nonce=None)
        anchored_at = response.tst_info.gen_time.astimezone(dt.UTC)
        return AnchorRecord(root=root, from_seq=from_seq, to_seq=to_seq, anchored_at=anchored_at)

    def _verify(self, response: TimeStampResponse, message: bytes, *, nonce: int | None) -> None:
        verifier = VerifierBuilder(roots=list(self._roots), nonce=nonce).build()
        try:
            verifier.verify_message(response, message)
        except (VerificationError, ValueError) as exc:
            raise AnchorError(f"timestamp token does not verify: {exc}") from None


def _decode(der: bytes) -> TimeStampResponse:
    try:
        return decode_timestamp_response(der)
    except ValueError:
        raise AnchorError("not an RFC 3161 timestamp response") from None


def _token_line(root: str, from_seq: int, to_seq: int, tsr: str) -> str:
    line = canonical_json(
        {"v": FORMAT_VERSION, "root": root, "from_seq": from_seq, "to_seq": to_seq, "tsr": tsr}
    )
    return line.decode("ascii")
