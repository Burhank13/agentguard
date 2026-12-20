"""The dashboard's login session: the operator token, traded for a short-lived cookie.

The cookie is `v1.<expires, unix seconds>.<HMAC-SHA256 of that, keyed by the token>`. It
holds no secret and nothing about the operator; it only proves that whoever got it knew
the operator token, until it expires. No server-side state, so:

- rotating `OPERATOR_TOKEN` ends every session at once (the old MACs stop matching);
- logging out clears the cookie in that browser, but a copy taken earlier keeps working
  until it expires. Hence the short lifetime.

Forms that change something also carry a CSRF token: an HMAC of the session cookie,
also keyed by the operator token. It is tied to that one session and ends with it, and a
page from another site cannot know it (it cannot read our pages or the cookie).

No I/O and no clock: callers pass `now`.
"""

import base64
import datetime as dt
import hashlib
import hmac
import secrets

VERSION = "v1"
LIFETIME = dt.timedelta(hours=8)
COOKIE_NAME = "agentguard_session"


def new_session(token: str, *, now: dt.datetime) -> str:
    """A cookie value valid from `now` for `LIFETIME`."""
    expires = int((now + LIFETIME).timestamp())
    return f"{VERSION}.{expires}.{_mac(token, expires)}"


def is_valid(token: str, cookie: str, *, now: dt.datetime) -> bool:
    """True if `cookie` was made with `token` and has not expired."""
    version, _, rest = cookie.partition(".")
    expires_text, _, mac = rest.partition(".")
    digits = expires_text.isascii() and expires_text.isdigit()  # isdigit alone allows "²"
    if version != VERSION or not digits or len(expires_text) > 12:
        return False
    expires = int(expires_text)
    if not secrets.compare_digest(mac.encode(), _mac(token, expires).encode()):
        return False
    return now.timestamp() < expires


def csrf_token(token: str, cookie: str) -> str:
    """The token every state-changing form of this session must send back."""
    return _hmac(token, f"agentguard-dashboard-csrf:{VERSION}:{cookie}")


def csrf_is_valid(token: str, cookie: str, given: str) -> bool:
    return secrets.compare_digest(given.encode(), csrf_token(token, cookie).encode())


def _mac(token: str, expires: int) -> str:
    return _hmac(token, f"agentguard-dashboard-session:{VERSION}:{expires}")


def _hmac(token: str, message: str) -> str:
    # Each message names what it is for, so a session MAC is useless as a CSRF token and
    # the other way round.
    digest = hmac.new(token.encode(), message.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
