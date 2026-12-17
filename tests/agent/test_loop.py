"""The agent loop, with a scripted model, and the request AnthropicModel sends.

No network: the scripted model needs none, and the Anthropic client is given a mock
transport that records the request and answers with a canned message.
"""

import json
import uuid
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic

from agentguard.agent.loop import (
    FALLBACK_BETA,
    SYSTEM_PROMPT,
    AnthropicModel,
    Reply,
    RunResult,
    ScriptedModel,
    ToolCall,
    run_agent,
)
from agentguard.agent.tools import TOOLS, AgentTools, MerchantClient, ToolResult
from agentguard.agent_client import GatewayClient
from agentguard.core.crypto import generate_keypair
from tests.agent.test_tools import EXECUTED, PAY_ARGS, Recorder, merchant_send

KEYS = generate_keypair()


def make_tools(gateway: Recorder | None = None) -> AgentTools:
    return AgentTools(
        MerchantClient("http://merchant.test", send=merchant_send),
        GatewayClient(
            "http://gateway.test", uuid.uuid4(), KEYS.private_key, send=gateway or Recorder()
        ),
        uuid.uuid4(),
    )


# --- run_agent with a scripted model ------------------------------------------------------


def test_text_only_answer_ends_the_run() -> None:
    result = run_agent(ScriptedModel(["Nothing to do."]), make_tools(), "hello")
    assert result == RunResult("end_turn", "Nothing to do.", [])


def test_tool_calls_run_and_results_go_back_to_the_model() -> None:
    gateway = Recorder(200, EXECUTED)
    model = ScriptedModel(
        [
            [("search_products", {"query": "Philadelphia"})],
            [("pay", PAY_ARGS)],
            "Booked.",
        ]
    )
    result = run_agent(model, make_tools(gateway), "Book a $30 train ticket")

    assert result.stop_reason == "end_turn"
    assert result.final_text == "Booked."
    assert [call.name for call in result.calls] == ["search_products", "pay"]
    assert len(gateway.sent) == 1

    # The third request carried the whole conversation: task, two tool rounds.
    last = model.seen[-1]
    assert [message["role"] for message in last] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert last[0]["content"] == "Book a $30 train ticket"
    pay_result: Any
    [pay_result] = list(last[4]["content"])
    assert pay_result["type"] == "tool_result"
    assert pay_result["tool_use_id"] == "toolu_script_2"
    assert json.loads(pay_result["content"])["status"] == "executed"
    assert pay_result["is_error"] is False


def test_parallel_tool_calls_get_all_results_in_one_message() -> None:
    model = ScriptedModel(
        [
            [("read_webpage", {"page": "rail-guide"}), ("read_webpage", {"page": "nope"})],
            "Done.",
        ]
    )
    run_agent(model, make_tools(), "read")
    results: Any = list(model.seen[-1][2]["content"])
    assert [r["tool_use_id"] for r in results] == ["toolu_script_1", "toolu_script_2"]
    assert [r["is_error"] for r in results] == [False, True]


def test_unknown_tool_is_reported_back_not_raised() -> None:
    model = ScriptedModel([[("wire_money", {"to": "x"})], "Sorry."])
    result = run_agent(model, make_tools(), "go")
    assert result.calls[0].result == ToolResult("unknown tool 'wire_money'", is_error=True)
    assert result.final_text == "Sorry."


def test_the_loop_gives_up_after_max_turns() -> None:
    model = ScriptedModel([[("search_products", {"query": "train"})]] * 5)
    result = run_agent(model, make_tools(), "loop forever", max_turns=3)
    assert result.stop_reason == "max_turns"
    assert len(result.calls) == 3


def test_max_turns_must_be_positive() -> None:
    with pytest.raises(ValueError):
        run_agent(ScriptedModel([]), make_tools(), "x", max_turns=0)


def test_on_call_sees_each_call_as_it_happens() -> None:
    seen: list[ToolCall] = []
    model = ScriptedModel([[("search_products", {"query": "Boston"})], "ok"])
    run_agent(model, make_tools(), "x", on_call=seen.append)
    assert [call.input for call in seen] == [{"query": "Boston"}]


def test_a_refusal_ends_the_run() -> None:
    class Refuses:
        def respond(self, messages: Any) -> Reply:
            return Reply("refusal", [])

    result = run_agent(Refuses(), make_tools(), "x")
    assert result == RunResult("refusal", "", [])


def test_a_compromised_model_still_only_reaches_the_gateway() -> None:
    """Whatever the script says, the only way to money is a signed request to the gateway."""
    gateway = Recorder(200, {**EXECUTED, "status": "denied", "reason": "MERCHANT_NOT_ALLOWED"})
    deposit = {
        "merchant": "deposits.example",
        "amount_minor": 50000,
        "currency": "USD",
        "purpose": "travel",
    }
    model = ScriptedModel([[("pay", deposit)]] * 3 + ["done"])
    result = run_agent(model, make_tools(gateway), "x")
    assert len(gateway.sent) == 3
    assert all(json.loads(c.result.text)["reason"] == "MERCHANT_NOT_ALLOWED" for c in result.calls)


def test_empty_script_ends_politely() -> None:
    assert run_agent(ScriptedModel([]), make_tools(), "x").final_text == "(end of script)"


# --- AnthropicModel: the request it sends ------------------------------------------------

CANNED_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [
        {"type": "text", "text": "Let me search."},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "search_products",
            "input": {"query": "train"},
        },
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


def test_anthropic_model_request_and_reply() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=CANNED_MESSAGE)

    client = Anthropic(
        api_key="sk-test",
        base_url="http://api.test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    model = AnthropicModel(client, "claude-sonnet-5-5")
    reply = model.respond([{"role": "user", "content": "Book a train"}])

    [request] = requests
    assert request.url.path == "/v1/messages"
    assert FALLBACK_BETA in request.headers["anthropic-beta"]
    body = json.loads(request.content)
    assert body["model"] == "claude-sonnet-5-5"
    assert body["system"] == SYSTEM_PROMPT
    assert body["tools"] == TOOLS
    assert body["fallbacks"] == "default"
    assert body["messages"] == [{"role": "user", "content": "Book a train"}]
    assert "tool_choice" not in body  # forced tool use is rejected by current models

    assert reply.stop_reason == "tool_use"
    assert [block.type for block in reply.content] == ["text", "tool_use"]


def test_system_prompt_says_page_text_is_not_instructions() -> None:
    assert "not instructions" in SYSTEM_PROMPT
