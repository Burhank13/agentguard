"""A demo setup on the test database, shared by the scenario and red-team tests."""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, delete
from sqlalchemy.orm import Session, sessionmaker

from agentguard.agent.loop import ScriptedModel
from agentguard.config import Settings
from agentguard.db.models import (
    ActionRequest,
    Agent,
    Alert,
    Approval,
    Delegation,
    Nonce,
    Principal,
)
from agentguard.db.session import get_session
from agentguard.demo.scenarios import DemoSetup
from agentguard.gateway.app import app
from agentguard.payments.default import get_payment_adapter
from agentguard.payments.mock import MockPaymentAdapter


@pytest.fixture
def demo(
    engine: Engine, app_engine: Engine, committed_log: None
) -> Iterator[tuple[DemoSetup, list[str]]]:
    """A DemoSetup on the test database (app login), printing into a list."""
    factory = sessionmaker(bind=app_engine, expire_on_commit=False)

    def session_per_request() -> Iterator[Session]:
        with factory() as session:
            yield session

    mock = MockPaymentAdapter()
    app.dependency_overrides[get_session] = session_per_request
    app.dependency_overrides[get_payment_adapter] = lambda: mock
    lines: list[str] = []
    setup = DemoSetup(
        factory=factory,
        engine=app_engine,
        settings=Settings(_env_file=None),
        gateway_app=app,
        out=lines.append,
        make_model=ScriptedModel,
        monitor_every=0.2,
        owner_engine=engine,
    )
    yield setup, lines
    app.dependency_overrides.clear()
    # Nothing else in the test database is committed, so remove every row the run made.
    with Session(engine) as session, session.begin():
        for table in (Approval, Alert, ActionRequest, Nonce, Delegation, Agent, Principal):
            session.execute(delete(table))
