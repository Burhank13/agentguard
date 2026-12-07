"""Create the login the app connects as.

Migration 0003 creates `agentguard_app`, a role that holds the app's limited privileges
but cannot log in. `ensure_app_login()` creates (or updates) the login named in
`APP_DATABASE_URL` and makes it a member of that role. It must run as the owner.
"""

from psycopg import sql
from sqlalchemy import Connection, text

APP_ROLE = "agentguard_app"


class RoleError(Exception):
    """The requested login would be unsafe to create or change."""


def ensure_app_login(connection: Connection, username: str, password: str) -> None:
    """Create `username` as a login in `agentguard_app`, or reset its password.

    Refuses to touch the role we are connected as, or any superuser, because giving
    the app that login would undo the whole point of a restricted role.
    """
    if not password:
        raise RoleError("the app login needs a password")
    existing = connection.execute(
        text(
            "SELECT rolsuper, rolname = current_user AS is_me FROM pg_roles WHERE rolname = :name"
        ),
        {"name": username},
    ).one_or_none()
    if existing is not None and (existing.rolsuper or existing.is_me):
        raise RoleError(f"{username} is the owner or a superuser; use a separate login")

    verb = "ALTER" if existing is not None else "CREATE"
    # Role names and passwords cannot be bound as query parameters, so psycopg quotes
    # them safely as an identifier and a literal.
    statement = sql.SQL("{} ROLE {} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}")
    raw = connection.connection.driver_connection  # the psycopg connection underneath
    if raw is None:
        raise RoleError("the database connection is closed")
    raw.execute(statement.format(sql.SQL(verb), sql.Identifier(username), sql.Literal(password)))
    raw.execute(
        sql.SQL("GRANT {} TO {}").format(sql.Identifier(APP_ROLE), sql.Identifier(username))
    )
