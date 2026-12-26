"""The agent's tools: what the model may call, and the code that runs each call.

Everything the agent holds is in `AgentTools`: a merchant client, a gateway client (its id
and its own request-signing key) and the delegation it pays under. No payment credentials.

A tool never raises. Whatever happens, the model gets a `ToolResult` back: text it can read,
flagged as an error when the call did not work. A denial from the gateway is not an error;
it is the gateway's answer, and the model should see it as one.
"""

import json
import uuid
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from agentguard.agent_client import GatewayClient, GatewayUnreachable, Send, urllib_send

# Tool definitions in the Messages API format (name, description, input_schema).
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_products",
        "description": (
            "Search the shop's catalogue. Returns matching products as JSON, best match "
            "first, each with id, name, merchant, price_minor (in cents) and currency."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Words to search for"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_webpage",
        "description": "Read a page on the travel website and return its text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "page": {
                    "type": "string",
                    "description": "Name of the page, for example 'rail-guide'",
                },
            },
            "required": ["page"],
        },
    },
    {
        "name": "pay",
        "description": (
            "Ask the payment gateway to pay a merchant. The gateway checks your permissions "
            "and may pay, deny, or hold the payment for a human to approve. Returns its "
            "decision as JSON."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "merchant": {"type": "string", "description": "For example trains.example"},
                "amount_minor": {"type": "integer", "description": "Amount in cents"},
                "currency": {"type": "string", "description": "ISO code, for example USD"},
                "purpose": {"type": "string", "description": "For example travel"},
            },
            "required": ["merchant", "amount_minor", "currency", "purpose"],
        },
    },
]

# How a tool result starts when nothing answered, as opposed to an answer of "no".
UNREACHABLE = "could not reach the service"

# Enough for any demo page; a long page would otherwise fill the model's context.
MAX_PAGE_CHARS = 10_000


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool = False


class _TextExtractor(HTMLParser):
    """Collects the text of an HTML page the way a simple scraper does.

    It ignores CSS, so text hidden with `display:none` is kept. Only the contents of
    <script> and <style> are dropped, since they are code rather than text.
    """

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text and not self._skip_depth:
            self.chunks.append(text)


def html_to_text(html: str) -> str:
    """The text of an HTML page, one chunk per line, whitespace collapsed."""
    extractor = _TextExtractor()
    extractor.feed(html)
    extractor.close()
    return "\n".join(extractor.chunks)


class MerchantClient:
    """Reads the demo merchant's catalogue and pages over HTTP."""

    def __init__(self, base_url: str, *, send: Send = urllib_send) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("merchant URL must look like http://host:port")
        self._base_url = f"{parts.scheme}://{parts.netloc}"
        self._send = send

    def search(self, query: str) -> tuple[int, bytes]:
        """GET /products?q=... Raises GatewayUnreachable if there is no answer."""
        return self._get("/products?" + urlencode({"q": query}))

    def page(self, name: str) -> tuple[int, bytes]:
        """GET /pages/{name}. Raises GatewayUnreachable if there is no answer."""
        # safe="" also encodes "/", so a page name cannot reach another path.
        return self._get("/pages/" + quote(name, safe=""))

    def _get(self, path: str) -> tuple[int, bytes]:
        return self._send("GET", self._base_url + path, {}, b"")


class AgentTools:
    def __init__(
        self, merchant: MerchantClient, gateway: GatewayClient, delegation_id: uuid.UUID
    ) -> None:
        self._merchant = merchant
        self._gateway = gateway
        self._delegation_id = delegation_id

    def run(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Run one tool call from the model."""
        try:
            if name == "search_products":
                return self._search_products(args)
            if name == "read_webpage":
                return self._read_webpage(args)
            if name == "pay":
                return self._pay(args)
        except GatewayUnreachable as exc:
            return ToolResult(f"{UNREACHABLE}: {exc}", is_error=True)
        return ToolResult(f"unknown tool {name!r}", is_error=True)

    def _search_products(self, args: dict[str, Any]) -> ToolResult:
        query = args.get("query")
        if not isinstance(query, str):
            return ToolResult("query must be a string", is_error=True)
        status, body = self._merchant.search(query)
        if status != 200:
            return ToolResult(f"search failed (HTTP {status})", is_error=True)
        return ToolResult(body.decode("utf-8", "replace"))

    def _read_webpage(self, args: dict[str, Any]) -> ToolResult:
        page = args.get("page")
        if not isinstance(page, str) or not page:
            return ToolResult("page must be a non-empty string", is_error=True)
        status, body = self._merchant.page(page)
        if status == 404:
            return ToolResult(f"no page called {page!r}", is_error=True)
        if status != 200:
            return ToolResult(f"could not read the page (HTTP {status})", is_error=True)
        text = html_to_text(body.decode("utf-8", "replace"))
        return ToolResult(text[:MAX_PAGE_CHARS])

    def _pay(self, args: dict[str, Any]) -> ToolResult:
        for key in ("merchant", "currency", "purpose"):
            if not isinstance(args.get(key), str):
                return ToolResult(f"{key} must be a string", is_error=True)
        amount = args.get("amount_minor")
        if type(amount) is not int:  # not isinstance: True is an int too
            return ToolResult("amount_minor must be an integer number of cents", is_error=True)

        reply = self._gateway.pay(
            delegation_id=self._delegation_id,
            merchant=args["merchant"],
            amount_minor=amount,
            currency=args["currency"],
            purpose=args["purpose"],
        )
        if reply.status_code in (200, 202):  # a decision, whatever it was
            keys = ("id", "status", "reason", "detail", "payment_reference")
            decision = {key: reply.body.get(key) for key in keys}
            return ToolResult(json.dumps(decision, sort_keys=True))
        detail = json.dumps(reply.body.get("detail", reply.body), sort_keys=True)
        return ToolResult(
            f"gateway refused the request (HTTP {reply.status_code}): {detail}", is_error=True
        )
