"""The agent-side client: it sends exactly what it signed, and reports what came back."""

import datetime as dt
import json
import socket
import uuid

import pytest

from agentguard.agent_client import GatewayClient, GatewayUnreachable, urllib_send
from agentguard.core.crypto import generate_keypair
from agentguard.core.request_signing import parse_headers, verify_request

AGENT_ID = uuid.uuid4()
DELEGATION_ID = uuid.uuid4()
KEYS = generate_keypair()


class Recorder:
    """A fake transport that records the request and plays back a canned answer."""

    def __init__(self, status: int = 200, body: bytes = b"{}") -> None:
        self.status = status
        self.body = body
        self.sent: list[tuple[str, str, dict[str, str], bytes]] = []

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, bytes]:
        self.sent.append((method, url, headers, body))
        return self.status, self.body


def client(send: Recorder, base_url: str = "http://gateway.test:8000") -> GatewayClient:
    return GatewayClient(base_url, AGENT_ID, KEYS.private_key, send=send)


def pay(gateway: GatewayClient) -> None:
    gateway.pay(
        delegation_id=DELEGATION_ID,
        merchant="trains.example",
        amount_minor=2_000,
        currency="USD",
        purpose="travel",
    )


def test_request_is_signed_over_exactly_what_is_sent() -> None:
    send = Recorder()
    pay(client(send))
    [(method, url, headers, body)] = send.sent
    assert (method, url) == ("POST", "http://gateway.test:8000/actions/pay")
    # The gateway's own check passes on the bytes and path that went over the wire.
    verify_request(
        parse_headers(headers),
        KEYS.public_key,
        method,
        "/actions/pay",
        body,
        now=dt.datetime.now(dt.UTC),
    )
    assert json.loads(body) == {
        "delegation_id": str(DELEGATION_ID),
        "merchant": "trains.example",
        "amount_minor": 2_000,
        "currency": "USD",
        "purpose": "travel",
    }


def test_each_request_gets_a_new_nonce() -> None:
    send = Recorder()
    gateway = client(send)
    pay(gateway)
    pay(gateway)
    first, second = (headers["X-Nonce"] for _, _, headers, _ in send.sent)
    assert first != second


def test_trailing_slash_on_the_gateway_url_is_fine() -> None:
    send = Recorder()
    pay(client(send, "https://gateway.test/"))
    assert send.sent[0][1] == "https://gateway.test/actions/pay"


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "gateway.test:8000",  # no scheme
        "ftp://gateway.test",
        "file:///etc/passwd",
        "http://gateway.test/prefix",  # the signed path would not match what the gateway sees
        "http://gateway.test?x=1",
        "http://gateway.test#top",
    ],
)
def test_unusable_gateway_urls_are_refused(base_url: str) -> None:
    with pytest.raises(ValueError, match="gateway URL"):
        client(Recorder(), base_url)


def test_reply_carries_the_status_and_json_body() -> None:
    reply = client(Recorder(401, b'{"detail":{"problem":"REPLAY"}}')).pay(
        delegation_id=DELEGATION_ID,
        merchant="trains.example",
        amount_minor=1,
        currency="USD",
        purpose="travel",
    )
    assert reply.status_code == 401
    assert reply.body == {"detail": {"problem": "REPLAY"}}


@pytest.mark.parametrize(
    ("raw", "detail"),
    [(b"Bad Gateway", "Bad Gateway"), (b"[1, 2]", [1, 2]), (b"\xff", "�")],
)
def test_reply_that_is_not_a_json_object_is_wrapped(raw: bytes, detail: object) -> None:
    send = Recorder(502, raw)
    reply = client(send).pay(
        delegation_id=DELEGATION_ID,
        merchant="trains.example",
        amount_minor=1,
        currency="USD",
        purpose="travel",
    )
    assert reply.body == {"detail": detail}


def test_no_answer_at_all_is_unreachable() -> None:
    # A port that was free a moment ago: nothing is listening there.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with pytest.raises(GatewayUnreachable):
        urllib_send("POST", f"http://127.0.0.1:{port}/actions/pay", {}, b"{}")
