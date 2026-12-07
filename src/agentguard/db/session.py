"""Engine and session factory."""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from agentguard.config import get_settings


@lru_cache
def get_engine() -> Engine:
    """Engine for the app: the restricted login, or the owner if none is configured."""
    settings = get_settings()
    return create_engine(settings.app_database_url or settings.database_url, pool_pre_ping=True)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session that is closed afterwards."""
    with get_session_factory()() as session:
        yield session
