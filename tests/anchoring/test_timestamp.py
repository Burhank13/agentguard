"""TimestampAnchor offline: a real FreeTSA token, recorded once, checked without a network.

The recorded token (data/freetsa_token_1_5.jsonl) was requested without a nonce for the
statement over FIXTURE_ROOT, seq 1..5, so a fake TSA can hand it back to `publish`.
Live requests are in test_timestamp_network.py (skipped unless --run-network).
"""

import base64
import datetime as dt
import hashlib
import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from agentguard.anchoring import timestamp
from agentguard.anchoring.base import AnchorError, ListableAnchor
from agentguard.anchoring.timestamp import (
    TimestampAnchor,
    load_certificates,
    statement,
    urllib_send,
)
from agentguard.core.canonical import canonical_json

DATA = Path(__file__).parent / "data"
FIXTURE_ROOT = hashlib.sha256(b"agentguard rfc3161 test fixture").hexdigest()
TOKEN_LINE = (DATA / "freetsa_token_1_5.jsonl").read_text(encoding="ascii").strip()
TSA_URL = "https://tsa.example/tsr"


@pytest.fixture(scope="module")
def freetsa_ca() -> list[x509.Certificate]:
    return load_certificates(DATA / "freetsa_cacert.pem")


def recorded_response() -> bytes:
    return base64.b64decode(json.loads(TOKEN_LINE)["tsr"])


class FakeTsa:
    """Answers every request with the same bytes, and remembers what it was sent."""

    def __init__(self, answer: bytes) -> None:
        self.answer = answer
        self.sent: list[bytes] = []

    def __call__(self, url: str, body: bytes) -> bytes:
        self.sent.append(body)
        return self.answer


def anchor_with(
    ca: list[x509.Certificate], tmp_path: Path, answer: bytes = b"", *, nonce: bool = False
) -> tuple[TimestampAnchor, FakeTsa]:
    tsa = FakeTsa(answer or recorded_response())
    return TimestampAnchor(TSA_URL, ca, tmp_path / "tokens.jsonl", send=tsa, nonce=nonce), tsa


def edited(**changes: object) -> str:
    """The token line with some fields changed, still in canonical form."""
    data = json.loads(TOKEN_LINE) | changes
    return canonical_json(data).decode("ascii")


# --- a real token, checked offline -------------------------------------------------------


def test_recorded_token_verifies_offline(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    anchor, tsa = anchor_with(freetsa_ca, tmp_path)
    record = anchor.fetch(TOKEN_LINE)
    assert (record.root, record.from_seq, record.to_seq) == (FIXTURE_ROOT, 1, 5)
    # The TSA's clock, in UTC; recorded on 2026-12-18.
    assert record.anchored_at.tzinfo == dt.UTC
    assert record.anchored_at.date() == dt.date(2026, 12, 18)
    assert tsa.sent == []  # checking needs no network


def test_is_listable(freetsa_ca: list[x509.Certificate], tmp_path: Path) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    assert isinstance(anchor, ListableAnchor)


# --- publishing --------------------------------------------------------------------------


def test_publish_returns_the_token_and_keeps_a_copy(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    ref = anchor.publish(FIXTURE_ROOT, 1, 5)
    assert ref == TOKEN_LINE
    assert anchor.token_file.read_text(encoding="ascii") == ref + "\n"
    [(listed_ref, record)] = list(anchor.records())
    assert listed_ref == ref
    assert record == anchor.fetch(ref)


def test_only_a_digest_goes_to_the_tsa(freetsa_ca: list[x509.Certificate], tmp_path: Path) -> None:
    anchor, tsa = anchor_with(freetsa_ca, tmp_path)
    anchor.publish(FIXTURE_ROOT, 1, 5)
    [body] = tsa.sent
    message = statement(FIXTURE_ROOT, 1, 5)
    assert hashlib.sha256(message).digest() in body
    assert message not in body
    assert FIXTURE_ROOT.encode() not in body
    assert bytes.fromhex(FIXTURE_ROOT) not in body
    assert len(body) < 100  # digest, algorithm, flags: nothing else fits


def test_statement_says_what_was_anchored() -> None:
    assert json.loads(statement(FIXTURE_ROOT, 1, 5)) == {
        "type": "agentguard.audit_anchor",
        "v": 1,
        "root": FIXTURE_ROOT,
        "from_seq": 1,
        "to_seq": 5,
    }


def test_a_replayed_answer_is_refused(freetsa_ca: list[x509.Certificate], tmp_path: Path) -> None:
    """With a nonce (the default), an old token handed back to us does not pass."""
    anchor, _ = anchor_with(freetsa_ca, tmp_path, nonce=True)
    with pytest.raises(AnchorError, match="does not verify: Nonce mismatch"):
        anchor.publish(FIXTURE_ROOT, 1, 5)
    assert not anchor.token_file.exists()


@pytest.mark.parametrize(("root", "from_seq", "to_seq"), [("ab" * 32, 1, 5), (FIXTURE_ROOT, 1, 6)])
def test_a_token_for_something_else_is_refused(
    freetsa_ca: list[x509.Certificate], tmp_path: Path, root: str, from_seq: int, to_seq: int
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError, match="does not verify: Mismatch between messages"):
        anchor.publish(root, from_seq, to_seq)
    assert not anchor.token_file.exists()


def test_a_garbage_answer_is_refused(freetsa_ca: list[x509.Certificate], tmp_path: Path) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path, b"<html>busy</html>")
    with pytest.raises(AnchorError, match="not an RFC 3161 timestamp response"):
        anchor.publish(FIXTURE_ROOT, 1, 5)
    assert not anchor.token_file.exists()


def test_a_tsa_that_fails_records_nothing(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    def down(url: str, body: bytes) -> bytes:
        raise AnchorError("the TSA did not answer")

    anchor = TimestampAnchor(TSA_URL, freetsa_ca, tmp_path / "t.jsonl", send=down)
    with pytest.raises(AnchorError, match="did not answer"):
        anchor.publish(FIXTURE_ROOT, 1, 5)
    assert not anchor.token_file.exists()


def test_a_token_too_big_to_store_is_refused(
    freetsa_ca: list[x509.Certificate], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(timestamp, "MAX_REF_LENGTH", 1_000)
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError, match="too large to store"):
        anchor.publish(FIXTURE_ROOT, 1, 5)
    assert not anchor.token_file.exists()


def test_publish_checks_its_input(freetsa_ca: list[x509.Certificate], tmp_path: Path) -> None:
    anchor, tsa = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError):
        anchor.publish("not-a-root", 1, 5)
    assert tsa.sent == []


# --- tampered or foreign tokens ----------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(edited(root="ab" * 32), id="other root"),
        pytest.param(edited(to_seq=4), id="shorter range"),
        pytest.param(edited(from_seq=2), id="other start"),
    ],
)
def test_editing_the_line_breaks_the_signature(
    freetsa_ca: list[x509.Certificate], tmp_path: Path, line: str
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError, match="does not verify: Mismatch between messages"):
        anchor.fetch(line)


def test_a_flipped_bit_in_the_token_is_caught(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    der = bytearray(recorded_response())
    der[len(der) // 3] ^= 0x01
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError):
        anchor.fetch(edited(tsr=base64.b64encode(bytes(der)).decode()))


def test_a_token_from_another_ca_is_refused(tmp_path: Path) -> None:
    """Pinning: only tokens that chain to the configured CA count."""
    anchor, _ = anchor_with([self_signed_ca()], tmp_path)
    with pytest.raises(AnchorError, match="does not verify"):
        anchor.fetch(TOKEN_LINE)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "not JSON"),
        ("[]", "expected fields"),
        (edited(extra=1), "expected fields"),
        (edited(v=2), "format version"),
        (TOKEN_LINE.replace('"v":1', '"v":true'), "format version"),
        (TOKEN_LINE.replace(",", ", ", 1), "canonical form"),
        (edited(tsr=12), "base64 text"),
        (edited(tsr="@@@"), "valid base64"),
        (edited(tsr=base64.b64encode(b"junk").decode()), "not an RFC 3161"),
        (edited(root="AB" * 32), "root"),
        ("é", "not ASCII"),
    ],
)
def test_malformed_lines_are_refused(
    freetsa_ca: list[x509.Certificate], tmp_path: Path, line: str, message: str
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    with pytest.raises(AnchorError, match=message):
        anchor.fetch(line)


# --- the token file ----------------------------------------------------------------------


def test_missing_token_file_lists_nothing(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    assert list(anchor.records()) == []


def test_a_bad_line_does_not_hide_the_others(
    freetsa_ca: list[x509.Certificate], tmp_path: Path
) -> None:
    anchor, _ = anchor_with(freetsa_ca, tmp_path)
    anchor.token_file.write_text(f"garbage\n{TOKEN_LINE}\n", encoding="ascii")
    (bad_ref, bad), (good_ref, good) = list(anchor.records())
    assert bad_ref == "garbage"
    assert isinstance(bad, AnchorError)
    assert good_ref == TOKEN_LINE
    assert good == anchor.fetch(TOKEN_LINE)


# --- setup -------------------------------------------------------------------------------


@pytest.mark.parametrize("url", ["ftp://tsa.example/", "file:///etc/passwd", "tsa.example/tsr", ""])
def test_only_http_tsa_urls(freetsa_ca: list[x509.Certificate], tmp_path: Path, url: str) -> None:
    with pytest.raises(AnchorError, match="TSA URL"):
        TimestampAnchor(url, freetsa_ca, tmp_path / "t.jsonl")


def test_a_ca_certificate_is_required(tmp_path: Path) -> None:
    with pytest.raises(AnchorError, match="CA certificate"):
        TimestampAnchor(TSA_URL, [], tmp_path / "t.jsonl")


def test_load_certificates_errors(tmp_path: Path) -> None:
    with pytest.raises(AnchorError, match="cannot read"):
        load_certificates(tmp_path / "missing.pem")
    (tmp_path / "junk.pem").write_text("not a certificate", encoding="ascii")
    with pytest.raises(AnchorError, match="does not contain PEM"):
        load_certificates(tmp_path / "junk.pem")


# --- the HTTP sender ---------------------------------------------------------------------


@pytest.fixture
def local_tsa() -> Iterator[tuple[str, list[bytes]]]:
    """A local HTTP server answering every POST with `answer[0]`."""
    answer = [b""]
    received: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            self.rfile.read(length)
            received.append(self.headers["Content-Type"])
            self.send_response(200)
            self.send_header("Content-Type", "application/timestamp-reply")
            self.end_headers()
            self.wfile.write(answer[0])

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/tsr", answer
    finally:
        server.shutdown()
        server.server_close()
    assert all(kind == "application/timestamp-query" for kind in received)


def test_urllib_send_posts_a_query(local_tsa: tuple[str, list[bytes]]) -> None:
    url, answer = local_tsa
    answer[0] = b"reply"
    assert urllib_send(url, b"query") == b"reply"


def test_urllib_send_caps_the_answer(
    local_tsa: tuple[str, list[bytes]], monkeypatch: pytest.MonkeyPatch
) -> None:
    url, answer = local_tsa
    monkeypatch.setattr(timestamp, "MAX_RESPONSE_BYTES", 10)
    answer[0] = b"x" * 11
    with pytest.raises(AnchorError, match="more than 10 bytes"):
        urllib_send(url, b"query")


def test_urllib_send_reports_an_unreachable_tsa() -> None:
    with pytest.raises(AnchorError, match="did not answer"):
        urllib_send("http://127.0.0.1:1/tsr", b"query")


def self_signed_ca() -> x509.Certificate:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Not FreeTSA")])
    now = dt.datetime.now(dt.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=3650))
        .not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    # Round-trip through PEM, as a configured CA file would be loaded.
    return x509.load_pem_x509_certificate(certificate.public_bytes(serialization.Encoding.PEM))
