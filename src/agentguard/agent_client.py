"""The agent's side of the gateway: sign each request with the agent's key and send it.

This is everything an agent holds: its id, its own private key and the gateway's address.
It never sees payment credentials. It asks; the gateway decides and pays.
"""

import datetime as dt
import json
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from agentguard.core.request_signing import sign_request

PAY_PATH = "/actions/pay"
TIMEOUT_SECONDS = 30

# (method, url, headers, body) -> (HTTP status, response body). Swappable for tests.
Send = Callable[[str, str, dict[str, str], bytes], tuple[int, bytes]]


class GatewayUnreachable(Exception):
    """No HTTP answer at all. The request may or may not have reached the gateway, so
    resending it is a new request, not a retry."""


@dataclass(frozen=True)
class GatewayReply:
    status_code: int
    body: dict[str, Any]


def urllib_send(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
    """Send one request with the standard library and return the status and body."""
    # S310 (URL schemes such as file:): GatewayClient only lets http and https through.
    request = urllib.request.Request(url, data=body, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:  # a 4xx or 5xx is still an answer
        return exc.code, exc.read()
    except OSError as exc:  # refused, timed out, DNS failure, ...
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        raise GatewayUnreachable(str(reason)) from None


def gateway_base_url(url: str) -> str:
    """`scheme://host:port` from a gateway URL; ValueError for anything else."""
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        # A path prefix would change the path the gateway sees, breaking the signature.
        raise ValueError("gateway URL must look like http://host:port, with no path")
    return f"{parts.scheme}://{parts.netloc}"


def parse_reply(status: int, raw: bytes) -> GatewayReply:
    """The reply as a JSON object; anything else is wrapped as {"detail": ...}."""
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = raw.decode("utf-8", "replace")
    if not isinstance(parsed, dict):
        parsed = {"detail": parsed}
    return GatewayReply(status, parsed)


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        agent_id: uuid.UUID,
        private_key: str,
        *,
        send: Send = urllib_send,
    ) -> None:
        self._base_url = gateway_base_url(base_url)
        self._agent_id = agent_id
        self._private_key = private_key
        self._send = send

    def pay(
        self,
        *,
        delegation_id: uuid.UUID,
        merchant: str,
        amount_minor: int,
        currency: str,
        purpose: str,
    ) -> GatewayReply:
        """Ask the gateway to pay. A 200 reply carries its decision, which may be a denial;
        a 202 reply means the request waits for a human."""
        payload = {
            "delegation_id": str(delegation_id),
            "merchant": merchant,
            "amount_minor": amount_minor,
            "currency": currency,
            "purpose": purpose,
        }
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return self._post(PAY_PATH, body)

    def _post(self, path: str, body: bytes) -> GatewayReply:
        headers = sign_request(
            self._agent_id, self._private_key, "POST", path, body, now=dt.datetime.now(dt.UTC)
        )
        headers["Content-Type"] = "application/json"
        status, raw = self._send("POST", self._base_url + path, headers, body)
        return parse_reply(status, raw)
