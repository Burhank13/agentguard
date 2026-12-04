import datetime as dt
from decimal import Decimal
from typing import Any

import pytest

from agentguard.core.canonical import CanonicalJSONError, JsonValue, canonical_json


def test_keys_are_sorted_and_whitespace_removed() -> None:
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'


def test_insertion_order_does_not_matter() -> None:
    first: JsonValue = {"amount": 500, "currency": "USD", "merchant": "rail.example"}
    second: JsonValue = {"merchant": "rail.example", "currency": "USD", "amount": 500}
    assert canonical_json(first) == canonical_json(second)


def test_nested_objects_are_sorted_too() -> None:
    value: JsonValue = {"z": {"y": 1, "x": [1, 2]}, "a": None}
    assert canonical_json(value) == b'{"a":null,"z":{"x":[1,2],"y":1}}'


def test_list_order_is_preserved() -> None:
    assert canonical_json([3, 1, 2]) == b"[3,1,2]"


def test_json_literals() -> None:
    assert canonical_json({"t": True, "f": False, "n": None}) == b'{"f":false,"n":null,"t":true}'


def test_integers_including_negative_and_large() -> None:
    assert canonical_json([-5, 0, 10**20]) == b"[-5,0,100000000000000000000]"


def test_non_ascii_text_is_escaped_to_ascii() -> None:
    result = canonical_json({"name": "café ☕"})
    assert result == b'{"name":"caf\u00e9 \u2615"}'
    assert result.isascii()


def test_same_input_always_gives_same_bytes() -> None:
    value: JsonValue = {"merchants": ["a.example", "b.example"], "cap": 5000, "purpose": "travel"}
    assert canonical_json(value) == canonical_json(value)


@pytest.mark.parametrize(
    ("value", "where"),
    [
        ({"amount": 1.5}, "$.amount"),
        ({"amount": 2.0}, "$.amount"),
        ({"amount": float("nan")}, "$.amount"),
        ({"amount": float("inf")}, "$.amount"),
        ({"items": [1, 2.5]}, "$.items[1]"),
        ({"a": {"b": [{"c": 0.1}]}}, "$.a.b[0].c"),
    ],
)
def test_floats_are_rejected_with_location(value: Any, where: str) -> None:
    with pytest.raises(CanonicalJSONError, match="floats are not allowed") as excinfo:
        canonical_json(value)
    assert str(excinfo.value).startswith(where + ":")


def test_non_string_keys_are_rejected() -> None:
    # json.dumps would silently turn 1 into "1", so these two keys would collide.
    value: Any = {1: "a", "1": "b"}
    with pytest.raises(CanonicalJSONError, match="keys must be strings"):
        canonical_json(value)


@pytest.mark.parametrize(
    "value",
    [
        (1, 2),
        {1, 2},
        b"bytes",
        Decimal("1.50"),
        dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        object(),
    ],
    ids=["tuple", "set", "bytes", "decimal", "datetime", "object"],
)
def test_unsupported_types_are_rejected(value: Any) -> None:
    with pytest.raises(CanonicalJSONError, match="unsupported type"):
        canonical_json({"x": value})


def test_error_is_a_value_error() -> None:
    assert issubclass(CanonicalJSONError, ValueError)
