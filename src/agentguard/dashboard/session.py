"""The dashboard's login session: the operator token, traded for a short-lived cookie.

The cookie is `v1.<expires, unix seconds>.<HMAC-SHA256 of that, keyed by the token>`. It
holds no secret and nothing about the operator; it only proves that whoever got it knew
the operator token, until it expires. No server-side state, so:

- rotating `OPERATOR_TOKEN` ends every session at once (the old MACs stop matching);
- logging out clears the cookie in that browser, but a copy taken earlier keeps working
  until it expires. Hence the short lifetime.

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


def _mac(token: str, expires: int) -> str:
    # The message names what it is for, so this MAC is useless as anything else.
    message = f"agentguard-dashboard-session:{VERSION}:{expires}".encode()
    digest = hmac.new(token.encode(), message, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
