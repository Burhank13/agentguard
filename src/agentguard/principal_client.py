"""The principal's side of the gateway: read their agent, and lift its freeze.

Runs wherever the principal's private key lives. Every call is signed here; the gateway
only ever sees signatures, never the key. The calls are plain reads and unfreezes: what
to show and whether to go ahead is up to the caller (the CLI asks the human).
"""

import datetime as dt
import json
import uuid
from collections.abc import Callable

from agentguard.agent_client import GatewayReply, Send, gateway_base_url, parse_reply, urllib_send
from agentguard.core.hashchain import format_timestamp
from agentguard.monitor.breaker import sign_read_agent, sign_unfreeze


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class PrincipalClient:
    def __init__(
        self,
        base_url: str,
        private_key: str,
        *,
        send: Send = urllib_send,
        now: Callable[[], dt.datetime] = _utc_now,
    ) -> None:
        self._base_url = gateway_base_url(base_url)
        self._private_key = private_key
        self._send = send
        self._now = now

    def read_agent(self, agent_id: uuid.UUID) -> GatewayReply:
        """`GET /agents/{id}`, signed: status, frozen_at, and the alerts behind a freeze."""
        headers = sign_read_agent(agent_id, self._private_key, now=self._now())
        status, raw = self._send("GET", f"{self._base_url}/agents/{agent_id}", headers, b"")
        return parse_reply(status, raw)

    def unfreeze_agent(self, agent_id: uuid.UUID, frozen_at: dt.datetime) -> GatewayReply:
        """Lift the freeze that began at `frozen_at`, and only that one: if the agent has
        been unfrozen and frozen again meanwhile, the gateway refuses (409 FROZEN_AGAIN)."""
        signature = sign_unfreeze(agent_id, frozen_at, self._private_key)
        payload = {"signature": signature, "frozen_at": format_timestamp(frozen_at)}
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        url = f"{self._base_url}/agents/{agent_id}/unfreeze"
        status, raw = self._send("POST", url, headers, body)
        return parse_reply(status, raw)
