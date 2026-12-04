"""Canonical JSON: the single exact byte form for anything that is signed or hashed.

Two parties must produce identical bytes for the same data, or signatures and hashes
will not match. Rules: sorted keys, no whitespace, ASCII-only output (non-ASCII text is
\\u-escaped), encoded as UTF-8. Only JSON-native types are accepted. Floats are rejected:
money is integer minor units, and float formatting is not something we want to sign.
"""

import json

type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | int | bool | None


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""


def canonical_json(value: JsonValue) -> bytes:
    """Return the canonical JSON encoding of `value` as UTF-8 bytes."""
    _check(value, "$")
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def _check(value: object, path: str) -> None:
    """Reject anything outside the allowed JSON types, naming where it was found."""
    if value is None or isinstance(value, str | int):  # bool is a subclass of int
        return
    if isinstance(value, float):
        raise CanonicalJSONError(f"{path}: floats are not allowed (use integer minor units)")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJSONError(
                    f"{path}: object keys must be strings, got {type(key).__name__}"
                )
            _check(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check(item, f"{path}[{index}]")
        return
    raise CanonicalJSONError(f"{path}: unsupported type {type(value).__name__}")
