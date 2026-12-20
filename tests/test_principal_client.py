"""The principal-side client: what it signs is what it sends, and only for the freeze given."""

import datetime as dt
import json
import uuid

import pytest

from agentguard.core.crypto import generate_keypair, verify
from agentguard.monitor.breaker import (
    HEADER_PRINCIPAL_SIGNATURE,
    HEADER_SIGNED_AT,
    read_agent_bytes,
    unfreeze_bytes,
)
from agentguard.principal_client import PrincipalClient
from tests.test_agent_client import Recorder

AGENT_ID = uuid.uuid4()
KEYS = generate_keypair()
NOW = dt.datetime(2026, 12, 20, 9, 30, 15, 123456, tzinfo=dt.UTC)
FROZEN_AT = dt.datetime(2026, 12, 20, 9, 0, 0, 654321, tzinfo=dt.UTC)


def client(send: Recorder, base_url: str = "http://gateway.test:8000") -> PrincipalClient:
    return PrincipalClient(base_url, KEYS.private_key, send=send, now=lambda: NOW)


def test_read_is_a_signed_get_for_that_agent() -> None:
    send = Recorder(200, b'{"status": "active"}')
    reply = client(send).read_agent(AGENT_ID)
    assert (reply.status_code, reply.body) == (200, {"status": "active"})

    [(method, url, headers, body)] = send.sent
    assert (method, url, body) == ("GET", f"http://gateway.test:8000/agents/{AGENT_ID}", b"")
    assert headers[HEADER_SIGNED_AT] == "2026-12-20T09:30:15Z"  # whole seconds, from `now`
    message = read_agent_bytes(AGENT_ID, headers[HEADER_SIGNED_AT])
    assert verify(KEYS.public_key, message, headers[HEADER_PRINCIPAL_SIGNATURE])


def test_unfreeze_signs_exactly_the_freeze_given() -> None:
    send = Recorder()
    client(send).unfreeze_agent(AGENT_ID, FROZEN_AT)

    [(method, url, headers, body)] = send.sent
    assert (method, url) == ("POST", f"http://gateway.test:8000/agents/{AGENT_ID}/unfreeze")
    assert headers == {"Content-Type": "application/json"}
    sent = json.loads(body)
    assert sent["frozen_at"] == "2026-12-20T09:00:00.654321Z"  # names the freeze signed for
    signature = sent["signature"]
    assert verify(KEYS.public_key, unfreeze_bytes(AGENT_ID, FROZEN_AT), signature)
    # Microseconds count: a freeze a moment later is a different freeze.
    later = FROZEN_AT + dt.timedelta(microseconds=1)
    assert not verify(KEYS.public_key, unfreeze_bytes(AGENT_ID, later), signature)


def test_the_private_key_never_leaves() -> None:
    send = Recorder()
    gateway = client(send)
    gateway.read_agent(AGENT_ID)
    gateway.unfreeze_agent(AGENT_ID, FROZEN_AT)
    for _, url, headers, body in send.sent:
        sent = url + json.dumps(headers) + body.decode()
        assert KEYS.private_key not in sent


def test_error_replies_come_back_as_they_are() -> None:
    send = Recorder(403, b'{"problem": "BAD_SIGNATURE", "detail": "no"}')
    reply = client(send).read_agent(AGENT_ID)
    assert (reply.status_code, reply.body["problem"]) == (403, "BAD_SIGNATURE")


@pytest.mark.parametrize("base_url", ["ftp://gateway.test", "http://gateway.test/prefix", ""])
def test_unusable_gateway_urls_are_refused(base_url: str) -> None:
    with pytest.raises(ValueError, match="gateway URL"):
        client(Recorder(), base_url)
