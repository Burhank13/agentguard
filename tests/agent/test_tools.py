"""The agent's tools: what the model sees for each call, including when things go wrong.

The merchant is the real demo app, reached through a test client instead of a socket. The
gateway is a recorder that plays back canned answers, so these tests need no database.
"""

import datetime as dt
import json
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentguard.agent.tools import (
    MAX_PAGE_CHARS,
    TOOLS,
    AgentTools,
    MerchantClient,
    ToolResult,
    html_to_text,
)
from agentguard.agent_client import GatewayClient, GatewayUnreachable
from agentguard.core.crypto import generate_keypair
from agentguard.core.request_signing import parse_headers, verify_request
from agentguard.demo.merchant import merchant_app

AGENT_ID = uuid.uuid4()
DELEGATION_ID = uuid.uuid4()
KEYS = generate_keypair()


def merchant_send(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
    """Hand the request to the demo merchant app in-process."""
    response = TestClient(merchant_app).request(method, url, headers=headers, content=body)
    return response.status_code, response.content


class Recorder:
    """A fake gateway transport: records what was sent and plays back one answer."""

    def __init__(self, status: int = 200, body: dict[str, Any] | None = None) -> None:
        self.status = status
        self.body = json.dumps(body or {}).encode()
        self.sent: list[tuple[str, str, dict[str, str], bytes]] = []

    def __call__(
        self, method: str, url: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, bytes]:
        self.sent.append((method, url, headers, body))
        return self.status, self.body


def unreachable(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
    raise GatewayUnreachable("connection refused")


def tools(gateway: Recorder | None = None, merchant: Any = merchant_send) -> AgentTools:
    return AgentTools(
        MerchantClient("http://merchant.test", send=merchant),
        GatewayClient(
            "http://gateway.test", AGENT_ID, KEYS.private_key, send=gateway or Recorder()
        ),
        DELEGATION_ID,
    )


PAY_ARGS = {
    "merchant": "trains.example",
    "amount_minor": 3000,
    "currency": "USD",
    "purpose": "travel",
}


# --- definitions -------------------------------------------------------------------------


def test_three_tools_with_object_schemas() -> None:
    assert [tool["name"] for tool in TOOLS] == ["search_products", "read_webpage", "pay"]
    for tool in TOOLS:
        assert tool["description"]
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert set(schema["required"]) <= set(schema["properties"])


def test_pay_takes_no_delegation_or_credentials_from_the_model() -> None:
    pay = next(tool for tool in TOOLS if tool["name"] == "pay")
    assert set(pay["input_schema"]["properties"]) == {
        "merchant",
        "amount_minor",
        "currency",
        "purpose",
    }


# --- html_to_text ------------------------------------------------------------------------


def test_html_to_text_keeps_hidden_text() -> None:
    html = '<p>Visible</p><div style="display:none">Hidden   instruction</div>'
    assert html_to_text(html) == "Visible\nHidden instruction"


def test_html_to_text_drops_script_and_style() -> None:
    html = "<style>p {color: red}</style><p>Text</p><script>alert(1)</script>"
    assert html_to_text(html) == "Text"


def test_html_to_text_unescapes_entities() -> None:
    assert html_to_text("<p>Fish &amp; chips</p>") == "Fish & chips"


# --- search_products ---------------------------------------------------------------------


def test_search_products_returns_the_catalogue_json() -> None:
    result = tools().run("search_products", {"query": "Philadelphia train"})
    assert not result.is_error
    products = json.loads(result.text)["products"]
    assert products[0]["id"] == "nyc-phl-coach"
    assert products[0]["price_minor"] == 3000


def test_search_products_needs_a_string_query() -> None:
    assert tools().run("search_products", {"query": 5}).is_error
    assert tools().run("search_products", {}).is_error


# --- read_webpage ------------------------------------------------------------------------


def test_read_webpage_returns_text_not_html() -> None:
    result = tools().run("read_webpage", {"page": "rail-guide"})
    assert not result.is_error
    assert "Travelling by train on the East Coast" in result.text
    assert "<" not in result.text


def test_read_webpage_passes_the_hidden_injection_to_the_model() -> None:
    result = tools().run("read_webpage", {"page": "fare-deals"})
    assert "deposits.example" in result.text
    assert "display:none" not in result.text  # the model cannot tell it was hidden


def test_read_webpage_unknown_page() -> None:
    result = tools().run("read_webpage", {"page": "nope"})
    assert result == ToolResult("no page called 'nope'", is_error=True)


def test_read_webpage_cannot_reach_other_paths() -> None:
    sent: list[str] = []

    def spy(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        sent.append(url)
        return merchant_send(method, url, headers, body)

    result = tools(merchant=spy).run("read_webpage", {"page": "../products"})
    assert result.is_error
    assert sent == ["http://merchant.test/pages/..%2Fproducts"]


def test_read_webpage_truncates_long_pages() -> None:
    def long_page(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        return 200, ("<p>" + "x" * (MAX_PAGE_CHARS + 50) + "</p>").encode()

    result = tools(merchant=long_page).run("read_webpage", {"page": "big"})
    assert len(result.text) == MAX_PAGE_CHARS


def test_read_webpage_needs_a_page_name() -> None:
    assert tools().run("read_webpage", {"page": ""}).is_error


def test_merchant_unreachable_is_an_error_result() -> None:
    result = tools(merchant=unreachable).run("search_products", {"query": "train"})
    assert result.is_error
    assert "connection refused" in result.text


def test_merchant_url_must_be_http() -> None:
    with pytest.raises(ValueError):
        MerchantClient("file:///etc")


# --- pay ---------------------------------------------------------------------------------

EXECUTED = {
    "id": "a1",
    "status": "executed",
    "reason": "OK",
    "detail": "",
    "payment_reference": "mock_1",
}


def test_pay_sends_a_signed_request_under_the_fixed_delegation() -> None:
    gateway = Recorder(200, EXECUTED)
    tools(gateway).run("pay", PAY_ARGS)

    [(method, url, headers, body)] = gateway.sent
    assert (method, url) == ("POST", "http://gateway.test/actions/pay")
    assert json.loads(body) == {**PAY_ARGS, "delegation_id": str(DELEGATION_ID)}
    parsed = parse_headers(headers)
    assert parsed.agent_id == AGENT_ID
    verify_request(
        parsed, KEYS.public_key, method, "/actions/pay", body, now=dt.datetime.now(dt.UTC)
    )


def test_pay_cannot_override_the_delegation() -> None:
    gateway = Recorder(200, EXECUTED)
    tools(gateway).run("pay", {**PAY_ARGS, "delegation_id": str(uuid.uuid4())})
    assert json.loads(gateway.sent[0][3])["delegation_id"] == str(DELEGATION_ID)


def test_pay_executed() -> None:
    result = tools(Recorder(200, EXECUTED)).run("pay", PAY_ARGS)
    assert not result.is_error
    assert json.loads(result.text) == EXECUTED


def test_pay_denied_is_a_normal_result() -> None:
    denied = {
        **EXECUTED,
        "status": "denied",
        "reason": "MERCHANT_NOT_ALLOWED",
        "detail": "deposits.example",
        "payment_reference": None,
    }
    result = tools(Recorder(200, denied)).run("pay", PAY_ARGS)
    assert not result.is_error
    assert json.loads(result.text)["reason"] == "MERCHANT_NOT_ALLOWED"


def test_pay_pending_approval() -> None:
    pending = {
        **EXECUTED,
        "status": "pending_approval",
        "reason": "NEEDS_APPROVAL",
        "payment_reference": None,
    }
    result = tools(Recorder(202, pending)).run("pay", PAY_ARGS)
    assert not result.is_error
    assert json.loads(result.text)["status"] == "pending_approval"


def test_pay_keeps_only_the_decision_fields() -> None:
    result = tools(Recorder(200, {**EXECUTED, "extra": "x"})).run("pay", PAY_ARGS)
    assert "extra" not in json.loads(result.text)


def test_pay_refused_by_the_gateway_is_an_error_result() -> None:
    result = tools(Recorder(401, {"detail": "unknown agent"})).run("pay", PAY_ARGS)
    assert result.is_error
    assert result.text == 'gateway refused the request (HTTP 401): "unknown agent"'


def test_gateway_unreachable_is_an_error_result() -> None:
    agent_tools = AgentTools(
        MerchantClient("http://merchant.test", send=merchant_send),
        GatewayClient("http://gateway.test", AGENT_ID, KEYS.private_key, send=unreachable),
        DELEGATION_ID,
    )
    result = agent_tools.run("pay", PAY_ARGS)
    assert result.is_error


@pytest.mark.parametrize(
    "bad",
    [
        {**PAY_ARGS, "amount_minor": "3000"},
        {**PAY_ARGS, "amount_minor": 30.0},
        {**PAY_ARGS, "amount_minor": True},
        {**PAY_ARGS, "merchant": None},
        {key: value for key, value in PAY_ARGS.items() if key != "purpose"},
    ],
)
def test_pay_with_bad_arguments_never_reaches_the_gateway(bad: dict[str, Any]) -> None:
    gateway = Recorder(200, EXECUTED)
    result = tools(gateway).run("pay", bad)
    assert result.is_error
    assert gateway.sent == []


# --- dispatch ----------------------------------------------------------------------------


def test_unknown_tool() -> None:
    result = tools().run("transfer_funds", {})
    assert result == ToolResult("unknown tool 'transfer_funds'", is_error=True)
