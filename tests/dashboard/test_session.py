"""The dashboard session cookie: made with the operator token, short-lived, unforgeable."""

import datetime as dt
import secrets

import pytest

from agentguard.dashboard.session import LIFETIME, csrf_is_valid, csrf_token, is_valid, new_session

TOKEN = secrets.token_urlsafe(32)
NOW = dt.datetime(2026, 12, 20, 9, 0, tzinfo=dt.UTC)


def test_a_new_session_is_valid_until_it_expires() -> None:
    cookie = new_session(TOKEN, now=NOW)
    assert is_valid(TOKEN, cookie, now=NOW)
    assert is_valid(TOKEN, cookie, now=NOW + LIFETIME - dt.timedelta(seconds=1))
    assert not is_valid(TOKEN, cookie, now=NOW + LIFETIME)


def test_rotating_the_token_ends_every_session() -> None:
    cookie = new_session(TOKEN, now=NOW)
    assert not is_valid(TOKEN + "-rotated", cookie, now=NOW)


def test_the_cookie_does_not_contain_the_token() -> None:
    assert TOKEN not in new_session(TOKEN, now=NOW)


def test_extending_the_expiry_breaks_the_mac() -> None:
    """The obvious forgery: keep the MAC, push the expiry a year out."""
    version, expires, mac = new_session(TOKEN, now=NOW).split(".")
    later = int(expires) + 365 * 24 * 3600
    assert not is_valid(TOKEN, f"{version}.{later}.{mac}", now=NOW)


@pytest.mark.parametrize(
    "cookie",
    [
        "",
        "v1",
        "v1.",
        "v1..",
        "v1.123",
        "v2.{expires}.{mac}",  # another version
        "v1.{expires}.",  # no MAC
        "v1.{expires}.{mac}x",
        "v1.-{expires}.{mac}",
        "v1.²{expires}.{mac}",  # str.isdigit() would accept "²"
        "v1.{expires}0000000000.{mac}",  # absurdly long expiry
        "v1.{expires}.{mac}.extra",
    ],
)
def test_malformed_cookies_are_refused(cookie: str) -> None:
    _, expires, mac = new_session(TOKEN, now=NOW).split(".")
    assert not is_valid(TOKEN, cookie.format(expires=expires, mac=mac), now=NOW)


# --- CSRF tokens ------------------------------------------------------------------------


def test_csrf_token_belongs_to_one_session_and_one_token() -> None:
    first = new_session(TOKEN, now=NOW)
    second = new_session(TOKEN, now=NOW + dt.timedelta(seconds=1))
    token = csrf_token(TOKEN, first)
    assert csrf_is_valid(TOKEN, first, token)
    assert not csrf_is_valid(TOKEN, second, token)
    assert not csrf_is_valid(TOKEN + "-rotated", first, token)


def test_csrf_token_and_session_mac_cannot_stand_in_for_each_other() -> None:
    cookie = new_session(TOKEN, now=NOW)
    assert not csrf_is_valid(TOKEN, cookie, cookie.split(".")[2])
    assert csrf_token(TOKEN, cookie) not in cookie


@pytest.mark.parametrize("given", ["", "é", "x" * 43])
def test_wrong_csrf_tokens(given: str) -> None:
    assert not csrf_is_valid(TOKEN, new_session(TOKEN, now=NOW), given)
