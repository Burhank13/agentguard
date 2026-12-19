"""A small in-memory Stripe behind the SDK's HTTP-client hook, for offline tests.

The real `stripe` SDK builds and sends every request, then parses the answer (including
error JSON into CardError, IdempotencyError, ...): only the network is replaced. It
implements just what the adapter uses: create (with confirm + manual capture), capture,
cancel, retrieve, and Stripe's idempotency rules (same key + same params → the saved
response replayed; same key + other params → 400 idempotency_error).
"""

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import stripe

from agentguard.payments.stripe_test import DECLINING_CARD

Response = tuple[str, int, Mapping[str, str]]


@dataclass
class Call:
    method: str
    path: str
    params: dict[str, str]
    idempotency_key: str | None
    authorization: str | None


@dataclass
class FakeStripe(stripe.HTTPClient):
    """Stripe, as far as the adapter can tell. Set `down` to make every call fail to connect."""

    intents: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)
    down: int = 0  # the next this-many calls fail to connect
    server_error: bool = False  # answer every call with a 500
    needs_action: bool = False  # new intents want 3-D Secure (status requires_action)
    _saved: dict[str, tuple[dict[str, str], Response]] = field(default_factory=dict)

    name = "fake"

    def __post_init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str] | None,
        post_data: Any = None,
        *,
        _usage: list[str] | None = None,
    ) -> Response:
        if isinstance(post_data, bytes):
            post_data = post_data.decode()
        params = dict(parse_qsl(post_data or ""))
        key = (headers or {}).get("Idempotency-Key")
        path = urlsplit(url).path
        with self._lock:
            authorization = (headers or {}).get("Authorization")
            self.calls.append(Call(method, path, params, key, authorization))
            if self.down:
                self.down -= 1
                raise stripe.APIConnectionError("fake network down", should_retry=True)
            if self.server_error:
                return _error(500, "api_error", "fake outage")
            if method == "post" and key is not None and key in self._saved:
                saved_params, saved = self._saved[key]
                if saved_params != params:
                    return _error(400, "idempotency_error", "Keys for idempotent requests…")
                return saved
            response = self._route(method, path, params)
            if method == "post" and key is not None:
                self._saved[key] = (params, response)
            return response

    def close(self) -> None:
        pass

    def lapse(self, intent_id: str) -> None:
        """The hold expires on Stripe's side (as it does after about 7 days)."""
        self.intents[intent_id]["status"] = "canceled"

    @property
    def stripe_calls(self) -> list[tuple[str, str]]:
        return [(call.method, call.path) for call in self.calls]

    def _route(self, method: str, path: str, params: dict[str, str]) -> Response:
        parts = path.strip("/").split("/")  # v1, payment_intents, [id], [action]
        if method == "post" and len(parts) == 2:
            return self._create(params)
        intent = self.intents.get(parts[2]) if len(parts) > 2 else None
        if intent is None:
            return _error(404, "invalid_request_error", "No such payment_intent")
        if method == "get":
            return _ok(intent)
        action = parts[3]
        allowed = {
            "capture": ("requires_capture",),
            "cancel": ("requires_capture", "requires_payment_method", "requires_action"),
        }
        if intent["status"] not in allowed[action]:
            return _error(
                400,
                "invalid_request_error",
                f"This PaymentIntent's {action} could not be performed (status {intent['status']})",
                code="payment_intent_unexpected_state",
            )
        intent["status"] = "succeeded" if action == "capture" else "canceled"
        return _ok(intent)

    def _create(self, params: dict[str, str]) -> Response:
        intent_id = f"pi_fake{len(self.intents) + 1}"
        if "error_on_requires_action" in params and "automatic_payment_methods[enabled]" in params:
            # Real Stripe refuses this combination (found against test mode, 2026-12-20).
            return _error(400, "invalid_request_error", "error_on_requires_action can't be used")
        declined = params["payment_method"] == DECLINING_CARD
        intent = {
            "id": intent_id,
            "object": "payment_intent",
            "amount": int(params["amount"]),
            "currency": params["currency"],
            "capture_method": params["capture_method"],
            "status": "requires_payment_method"
            if declined
            else "requires_action"
            if self.needs_action
            else "requires_capture",
            "metadata": {k[9:-1]: v for k, v in params.items() if k.startswith("metadata[")},
        }
        self.intents[intent_id] = intent
        if declined:
            return _error(
                402,
                "card_error",
                "Your card was declined.",
                code="card_declined",
                decline_code="generic_decline",
                payment_intent=intent,
            )
        return _ok(intent)


def _ok(body: dict[str, Any]) -> Response:
    return json.dumps(body), 200, {}


def _error(status: int, kind: str, message: str, **extra: Any) -> Response:
    return json.dumps({"error": {"type": kind, "message": message, **extra}}), status, {}
