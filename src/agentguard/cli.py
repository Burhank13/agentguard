"""AgentGuard command-line interface.

Most commands are operator tools that talk to the database directly, as the restricted app
login (only `db create-app-user` uses the owner). `delegation issue` reads the principal's
private key: it signs locally and stores only the payload and signature.

`agent pay` is different: it acts as the agent, signing a request with the agent's key and
sending it to the gateway over HTTP. It never touches the database or any payment key.
Likewise `agent show --key` and `agent unfreeze --key` act as the agent's principal,
through the gateway, signing with the principal's key.
"""

import datetime as dt
import json
import os
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from agentguard import __version__
from agentguard.agent_client import (
    GatewayClient,
    GatewayReply,
    GatewayUnreachable,
    Send,
    urllib_send,
)
from agentguard.anchoring.base import Anchor, AnchorError
from agentguard.anchoring.check import AnchorCheck
from agentguard.anchoring.check import ref_label as _ref_label
from agentguard.anchoring.factory import get_anchor
from agentguard.anchoring.proof import InclusionProof, prove_entry
from agentguard.anchoring.service import anchor_new_entries
from agentguard.approvals.service import (
    ApprovalError,
    Outcome,
    approve_and_pay,
    expires_at,
    pending,
    reject,
)
from agentguard.audit import events
from agentguard.audit.query import DEFAULT_PAGE, MAX_PAGE, read_entries
from agentguard.audit.verifier import AuditReport, verify_database
from agentguard.config import Settings, get_settings
from agentguard.core.crypto import (
    CryptoError,
    generate_keypair,
    public_key_from_private,
    validate_public_key,
)
from agentguard.core.hashchain import format_timestamp
from agentguard.db.models import Agent, Delegation, Principal
from agentguard.db.roles import APP_ROLE, RoleError, ensure_app_login
from agentguard.db.session import get_engine, get_session_factory
from agentguard.delegation.schema import DelegationPayload
from agentguard.delegation.service import (
    DelegationError,
    issue,
    revoke,
    sign_delegation,
    verify_delegation,
)
from agentguard.demo import REDTEAM, SCENARIO_NAMES
from agentguard.gateway.agents import agent_view
from agentguard.gateway.app import app as gateway_app
from agentguard.monitor.breaker import BreakerError, unfreeze
from agentguard.monitor.runner import PassResult, run_pass
from agentguard.payments.default import get_payment_adapter
from agentguard.principal_client import PrincipalClient
from agentguard.spending import PaymentOutcomeUnknown

DEFAULT_GATEWAY = "http://127.0.0.1:8000"
# How the principal commands reach the gateway; tests swap it for an in-process app.
_gateway_send: Send = urllib_send

if TYPE_CHECKING:
    # Only the demo commands need these, and they import them when they run: the Anthropic
    # SDK alone takes seconds to load, which every other command would otherwise pay.
    from agentguard.agent.loop import Model, ScriptedTurn
    from agentguard.demo.seed import SeedResult

app = typer.Typer(
    help="AgentGuard: a trust layer for AI agents that spend money.", no_args_is_help=True
)
keys_app = typer.Typer(help="Create signing keys.", no_args_is_help=True)
principal_app = typer.Typer(help="Manage principals.", no_args_is_help=True)
agent_app = typer.Typer(help="Manage agents.", no_args_is_help=True)
delegation_app = typer.Typer(help="Issue, inspect and revoke delegations.", no_args_is_help=True)
app.add_typer(keys_app, name="keys")
app.add_typer(principal_app, name="principal")
app.add_typer(agent_app, name="agent")
app.add_typer(delegation_app, name="delegation")
db_app = typer.Typer(help="Database administration (runs as the owner).", no_args_is_help=True)
app.add_typer(db_app, name="db")
audit_app = typer.Typer(help="Read and verify the audit log.", no_args_is_help=True)
app.add_typer(audit_app, name="audit")
approvals_app = typer.Typer(
    help="Decide payments waiting for approval (as the operator).", no_args_is_help=True
)
app.add_typer(approvals_app, name="approvals")
monitor_app = typer.Typer(help="Watch agents for trouble.", no_args_is_help=True)
app.add_typer(monitor_app, name="monitor")
demo_app = typer.Typer(help="Run the demo scenarios end to end.", no_args_is_help=True)
app.add_typer(demo_app, name="demo")
anchor_app = typer.Typer(
    help="Anchor the audit log to an outside witness (ANCHOR_TYPE).", no_args_is_help=True
)
app.add_typer(anchor_app, name="anchor")


@app.callback()
def main() -> None:
    """AgentGuard command-line interface."""


@app.command()
def version() -> None:
    """Print the AgentGuard version."""
    typer.echo(__version__)


@keys_app.command("new")
def keys_new(
    path: Annotated[Path, typer.Argument(help="File for the private key; must end in .key")],
) -> None:
    """Create a key pair: save the private key to a file and print the public key."""
    if path.suffix != ".key":
        _fail("the file name must end in .key so that git ignores it")
    pair = generate_keypair()
    try:
        # O_EXCL: never overwrite an existing key. 0o600: owner-only (ignored on Windows).
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="ascii") as file:
            file.write(pair.private_key + "\n")
    except FileExistsError:
        _fail(f"{path} already exists; refusing to overwrite a key")
    except OSError as exc:
        _fail(f"cannot write {path}: {exc.strerror}")
    typer.echo(f"private key: {path}")
    typer.echo(f"public key:  {pair.public_key}")


@principal_app.command("create")
def principal_create(
    name: Annotated[str, typer.Option(help="Name of the person or organisation")],
    public_key: Annotated[str, typer.Option(help="Public key printed by `keys new`")],
) -> None:
    """Register a principal and print its id."""
    _check_name(name)
    _check_key(public_key)
    with _transaction() as session:
        principal = Principal(name=name, public_key=public_key)
        session.add(principal)
        session.flush()
        events.principal_registered(session, principal, actor=events.CLI)
    typer.echo(f"principal id: {principal.id}")


@agent_app.command("create")
def agent_create(
    principal_id: Annotated[uuid.UUID, typer.Option(help="Owner of the agent")],
    name: Annotated[str, typer.Option(help="Name of the agent")],
    public_key: Annotated[str, typer.Option(help="The agent's public key")],
) -> None:
    """Register an agent under a principal and print its id."""
    _check_name(name)
    _check_key(public_key)
    with _transaction() as session:
        if session.get(Principal, principal_id) is None:
            _fail(f"no principal with id {principal_id}")
        agent = Agent(principal_id=principal_id, name=name, public_key=public_key)
        session.add(agent)
        session.flush()
        events.agent_registered(session, agent, actor=events.CLI)
    typer.echo(f"agent id: {agent.id}")


@agent_app.command("pay")
def agent_pay(
    agent_id: Annotated[uuid.UUID, typer.Option(help="The agent making the request")],
    key: Annotated[Path, typer.Option(help="The agent's private key file")],
    delegation_id: Annotated[uuid.UUID, typer.Option(help="Delegation to pay under")],
    merchant: Annotated[str, typer.Option(help="For example trains.example")],
    amount_minor: Annotated[int, typer.Option(help="Amount in cents")],
    currency: Annotated[str, typer.Option(help="For example USD")],
    purpose: Annotated[str, typer.Option(help="For example travel")],
    gateway: Annotated[str, typer.Option(help="Gateway address")] = DEFAULT_GATEWAY,
) -> None:
    """Ask the gateway to pay, as the agent. Exit code 0 if paid, 2 if not, 1 on error."""
    private_key = _read_private_key(key)
    try:
        client = GatewayClient(gateway, agent_id, private_key)
        reply = client.pay(
            delegation_id=delegation_id,
            merchant=merchant,
            amount_minor=amount_minor,
            currency=currency,
            purpose=purpose,
        )
    except ValueError as exc:
        _fail(str(exc))
    except GatewayUnreachable as exc:
        _fail(f"cannot reach the gateway at {gateway}: {exc}")

    if reply.status_code not in (200, 202):  # 202: waiting for approval
        _fail_refused(reply)

    decision = reply.body
    typer.echo(f"request id: {decision['id']}")
    typer.echo(f"status:     {decision['status']}")
    typer.echo(f"reason:     {decision['reason']}")
    if decision["detail"]:
        typer.echo(f"detail:     {decision['detail']}")
    if decision["payment_reference"]:
        typer.echo(f"reference:  {decision['payment_reference']}")
    if decision["status"] != "executed":
        raise typer.Exit(code=2)


PrincipalKeyOption = Annotated[
    Path | None,
    typer.Option(
        help="The agent's principal's private key file: act as the principal, through the "
        "gateway. Without it, act as the operator, in the database."
    ),
]
GatewayOption = Annotated[str, typer.Option(help="Gateway address (with --key)")]


@agent_app.command("show")
def agent_show(
    agent_id: uuid.UUID,
    key: PrincipalKeyOption = None,
    gateway: GatewayOption = DEFAULT_GATEWAY,
) -> None:
    """Print an agent's status and, if frozen, since when and the alerts behind it."""
    if key is None:
        with _transaction() as session:
            agent = session.get(Agent, agent_id)
            if agent is None:
                _fail(f"no agent with id {agent_id}")
            view = agent_view(session, agent).model_dump(mode="json")
    else:
        view = _read_as_principal(_principal_client(gateway, key), gateway, agent_id)
    _print_agent(view)


@agent_app.command("unfreeze")
def agent_unfreeze(
    agent_id: uuid.UUID,
    key: PrincipalKeyOption = None,
    gateway: GatewayOption = DEFAULT_GATEWAY,
    yes: Annotated[
        bool, typer.Option("--yes", help="With --key: do not ask before lifting the freeze")
    ] = False,
) -> None:
    """Lift an agent's freeze. Check why it was frozen first (`agent show`).

    With --key, as the principal: shows the freeze and why, asks, then signs the unfreeze
    for exactly the freeze shown. If it was lifted and frozen again meanwhile, nothing is
    lifted: run it again to see the new freeze.
    """
    if key is None:
        with _transaction() as session:
            unfreeze(session, agent_id, actor=events.CLI, now=_now())
        typer.echo(f"unfrozen: {agent_id}")
        return

    client = _principal_client(gateway, key)
    view = _read_as_principal(client, gateway, agent_id)
    _print_agent(view)
    if view["status"] != "frozen":
        _fail(f"agent {agent_id} is not frozen")
    if not yes:
        typer.confirm("Lift this freeze?", abort=True)
    frozen_at = dt.datetime.fromisoformat(view["frozen_at"])
    reply = _call_gateway(gateway, lambda: client.unfreeze_agent(agent_id, frozen_at))
    if reply.body.get("problem") == "FROZEN_AGAIN":
        _fail(f"{reply.body['detail']}. Nothing was lifted: run this again to see the new freeze.")
    if reply.status_code != 200:
        _fail_refused(reply)
    typer.echo(f"unfrozen: {agent_id}")


def _principal_client(gateway: str, key: Path) -> PrincipalClient:
    try:
        return PrincipalClient(gateway, _read_private_key(key), send=_gateway_send, now=_now)
    except ValueError as exc:  # an unusable gateway URL
        _fail(str(exc))


def _read_as_principal(
    client: PrincipalClient, gateway: str, agent_id: uuid.UUID
) -> dict[str, Any]:
    reply = _call_gateway(gateway, lambda: client.read_agent(agent_id))
    if reply.status_code != 200:
        _fail_refused(reply)
    return reply.body


def _call_gateway(gateway: str, call: Callable[[], GatewayReply]) -> GatewayReply:
    try:
        return call()
    except GatewayUnreachable as exc:
        _fail(f"cannot reach the gateway at {gateway}: {exc}")


def _fail_refused(reply: GatewayReply) -> NoReturn:
    detail = reply.body.get("detail", reply.body)
    text = detail if isinstance(detail, str) else json.dumps(detail, sort_keys=True)
    _fail(f"gateway refused the request (HTTP {reply.status_code}): {text}")


def _print_agent(view: dict[str, Any]) -> None:
    """An agent as `agent_view` shows it (the JSON form), from either source."""
    typer.echo(f"agent id:  {view['id']}")
    typer.echo(f"principal: {view['principal_id']}")
    typer.echo(f"status:    {view['status']}")
    if view["frozen_at"] is None:
        return
    # The exact form an unfreeze signature covers.
    typer.echo(f"frozen at: {format_timestamp(dt.datetime.fromisoformat(view['frozen_at']))}")
    if view["freeze_id"] is not None:
        typer.echo(f"freeze id: {view['freeze_id']}")
    alerts = view["freeze_alerts"]
    if not alerts:
        typer.echo("why:       no alerts linked to this freeze (frozen by hand)")
        return
    typer.echo("why:")
    for alert in alerts:
        details = json.dumps(alert["details"], sort_keys=True, separators=(",", ":"))
        typer.echo(f"  {alert['rule']} ({alert['severity']}): {details}")


@delegation_app.command("issue")
def delegation_issue(
    agent_id: Annotated[uuid.UUID, typer.Option(help="Agent receiving the delegation")],
    key: Annotated[Path, typer.Option(help="The principal's private key file")],
    cap_minor: Annotated[int, typer.Option(help="Spend cap per period, in cents")],
    currency: Annotated[str, typer.Option(help="For example USD")],
    period: Annotated[str, typer.Option(help="day, week or month")],
    merchant: Annotated[list[str], typer.Option(help="Allowed merchant; repeat for more")],
    purpose: Annotated[str, typer.Option(help="For example travel")],
    approval_threshold_minor: Annotated[
        int, typer.Option(help="Amounts above this need human approval, in cents")
    ],
    valid_days: Annotated[int, typer.Option(min=1, max=365, help="Lifetime in days")] = 30,
    not_before: Annotated[
        str | None, typer.Option(help="Start time such as 2027-01-31T09:00:00Z; default now")
    ] = None,
) -> None:
    """Sign a delegation with the principal's key and store it."""
    private_key = _read_private_key(key)
    start = (
        _parse_time(not_before) if not_before else dt.datetime.now(dt.UTC).replace(microsecond=0)
    )
    with _transaction() as session:
        agent = session.get(Agent, agent_id)
        if agent is None:
            _fail(f"no agent with id {agent_id}")
        try:
            payload = DelegationPayload.model_validate(
                {
                    "principal_id": agent.principal_id,
                    "agent_id": agent.id,
                    "agent_public_key": agent.public_key,
                    "spend_cap_minor": cap_minor,
                    "currency": currency,
                    "period": period,
                    "merchant_allowlist": merchant,
                    "purpose": purpose,
                    "approval_threshold_minor": approval_threshold_minor,
                    "not_before": start,
                    "expires_at": start + dt.timedelta(days=valid_days),
                }
            )
        except ValidationError as exc:
            _fail(_describe(exc))
        delegation = issue(session, payload, sign_delegation(payload, private_key))
    typer.echo(f"delegation id: {delegation.id}")
    typer.echo(f"expires at:    {_format_time(payload.expires_at)}")


@delegation_app.command("show")
def delegation_show(delegation_id: uuid.UUID) -> None:
    """Print a delegation and whether it is currently valid."""
    with _transaction() as session:
        delegation = session.get(Delegation, delegation_id)
        if delegation is None:
            _fail(f"no delegation with id {delegation_id}")
        result = verify_delegation(session, delegation_id)
    typer.echo(f"status:     {'VALID' if result.ok else result.problem}")
    if delegation.revoked_at is not None:
        typer.echo(f"revoked at: {_format_time(delegation.revoked_at)}")
    typer.echo(f"signature:  {delegation.signature}")
    typer.echo(f"payload:    {delegation.payload_json}")


@delegation_app.command("revoke")
def delegation_revoke(delegation_id: uuid.UUID) -> None:
    """Permanently revoke a delegation."""
    with _transaction() as session:
        revoke(session, delegation_id, actor=events.CLI)
    typer.echo(f"revoked: {delegation_id}")


@audit_app.command("verify")
def audit_verify() -> None:
    """Check the log's hash chain, the database against it, and the log against the
    witness (if ANCHOR_TYPE is set). Exit code 1 if tampered."""
    try:
        report = verify_database(get_engine(), _anchor_or_none())
    except OperationalError:
        _fail("cannot reach the database; is `docker compose up -d` running?")
    _print_report(report)
    _print_anchor_check(report.anchors, last_seq=report.chain.last_seq)
    if not report.ok:
        raise typer.Exit(code=1)


@audit_app.command("prove")
def audit_prove(
    seq: Annotated[int, typer.Argument(min=1, help="The entry to prove")],
) -> None:
    """Prove one entry is in an anchored range: its Merkle path to the witness's root.

    Exit code 0 if the proof verifies, 1 if it does not or cannot be built.
    """
    anchor = _configured_anchor()
    with _transaction() as session:
        proof = prove_entry(session, anchor, seq)
    _print_proof(proof)
    if not (proof.verifies and proof.entry_intact):
        raise typer.Exit(code=1)


@anchor_app.command("run")
def anchor_run(
    every: Annotated[
        int | None,
        typer.Option(
            min=1, help="Repeat every N seconds until Ctrl+C (default ANCHOR_EVERY_SECONDS)"
        ),
    ] = None,
    once: Annotated[
        bool, typer.Option("--once", help="Run once, even if ANCHOR_EVERY_SECONDS is set")
    ] = False,
) -> None:
    """Anchor every audit entry since the last anchor: once, or on a schedule.

    On a schedule, a failed run (witness down, broken chain) is reported and retried at the
    next interval rather than ending the loop.
    """
    anchor = _configured_anchor()
    interval = None if once else (every or get_settings().anchor_every_seconds)
    if interval is None:
        with _session() as session:
            row = anchor_new_entries(session, anchor)
            session.commit()
        if row is None:
            typer.echo("nothing new to anchor")
            return
        typer.echo(f"anchored:  seq {row.from_seq}..{row.to_seq}")
        typer.echo(f"root:      {row.merkle_root}")
        typer.echo(f"witness:   {row.anchor_type} {_ref_label(row.anchor_ref)}")
        return

    typer.echo(f"anchoring to {anchor.anchor_type} every {interval}s; Ctrl+C to stop")
    try:
        while True:
            _anchor_scheduled(anchor)
            _sleep(interval)
    except KeyboardInterrupt:
        typer.echo("stopped")


def _anchor_scheduled(anchor: Anchor) -> None:
    """One scheduled run, reported on one line. Failures are printed, not raised."""
    stamp = _format_time(_now())
    try:
        with get_session_factory()() as session:
            row = anchor_new_entries(session, anchor)
            session.commit()
    except AnchorError as exc:
        typer.echo(f"{stamp}  anchoring FAILED, retrying next time: {exc}", err=True)
        return
    except OperationalError:
        typer.echo(f"{stamp}  anchoring FAILED, retrying next time: database unreachable", err=True)
        return
    if row is None:
        typer.echo(f"{stamp}  nothing new to anchor")
    else:
        typer.echo(
            f"{stamp}  anchored seq {row.from_seq}..{row.to_seq}  {_ref_label(row.anchor_ref)}"
        )


@audit_app.command("show")
def audit_show(
    agent: Annotated[uuid.UUID | None, typer.Option(help="Only entries about this agent")] = None,
    from_seq: Annotated[int, typer.Option(min=1, help="First seq to show")] = 1,
    limit: Annotated[int, typer.Option(min=1, max=MAX_PAGE, help="Most entries to show")] = (
        DEFAULT_PAGE
    ),
) -> None:
    """Print log entries, oldest first. Does not check hashes: use `audit verify` for that."""
    with _transaction() as session:
        page = read_entries(session, agent_id=agent, from_seq=from_seq, limit=limit)
    if not page.entries:
        typer.echo("no entries")
    for entry in page.entries:
        typer.echo(
            f"{entry.seq:>6}  {format_timestamp(entry.created_at)}  {entry.event_type:<24} "
            f"{entry.actor}  {entry.payload_json}"
        )
    if page.next_from_seq is not None:
        typer.echo(f"more: --from-seq {page.next_from_seq}")


@approvals_app.command("list")
def approvals_list(
    agent: Annotated[uuid.UUID | None, typer.Option(help="Only this agent's requests")] = None,
) -> None:
    """List payments waiting for a decision, oldest first."""
    ttl = get_settings().approval_ttl
    now = _now()
    with _transaction() as session:
        waiting = pending(session, agent_id=agent)
    if not waiting:
        typer.echo("nothing waiting for approval")
    for action in waiting:
        deadline = expires_at(action, ttl)
        late = "  EXPIRED" if now >= deadline else ""
        typer.echo(
            f"{action.id}  {action.amount_minor} {action.currency}  {action.merchant}"
            f"  {action.purpose}  agent {action.agent_id}"
            f"  expires {_format_time(deadline)}{late}"
        )


@approvals_app.command("approve")
def approvals_approve(action_id: uuid.UUID) -> None:
    """Approve a payment and pay it, if the policy still allows it. Exit 0 if paid, else 2."""
    with _session() as session:
        try:
            outcome = approve_and_pay(
                session,
                get_payment_adapter(),
                action_id,
                actor=events.CLI,
                now=_now(),
                approval_ttl=get_settings().approval_ttl,
            )
        except PaymentOutcomeUnknown:
            _fail(f"approved, but the payment outcome is unknown for {action_id}")
    _print_outcome(outcome)
    if outcome.action.status != "executed":
        raise typer.Exit(code=2)


@approvals_app.command("reject")
def approvals_reject(action_id: uuid.UUID) -> None:
    """Reject a payment that is waiting for approval."""
    with _transaction() as session:
        outcome = reject(
            session,
            action_id,
            actor=events.CLI,
            now=_now(),
            approval_ttl=get_settings().approval_ttl,
        )
    _print_outcome(outcome)


@monitor_app.command("run")
def monitor_run(
    every: Annotated[
        int | None, typer.Option(min=1, help="Repeat every N seconds until Ctrl+C")
    ] = None,
) -> None:
    """Expire stale approvals, then check every recently active agent; freeze on high alerts."""
    settings = get_settings()
    try:
        while True:
            with _session() as session:
                result = run_pass(
                    session,
                    now=_now(),
                    thresholds=settings.monitor_thresholds,
                    approval_ttl=settings.approval_ttl,
                )
            _print_pass(result)
            if every is None:
                return
            _sleep(every)
    except KeyboardInterrupt:
        typer.echo("stopped")


@demo_app.command("seed")
def demo_seed(
    keys_dir: Annotated[
        Path, typer.Option(help="Where to save the demo's private keys (a folder per run)")
    ] = Path("demo-keys"),
) -> None:
    """Fill the database with a ready-to-demo state: a principal, two agents, payments
    paid, denied and waiting for approval, an agent frozen by the monitor, and the log
    anchored (if ANCHOR_TYPE is set). Each run adds a new set; nothing is replaced.
    """
    from agentguard.demo import seed as seeding  # brings in the agent and the Anthropic SDK

    settings = get_settings()
    try:
        result = seeding.seed(
            get_session_factory(),
            gateway_app,
            settings,
            keys_dir=keys_dir,
            anchor=_anchor_or_none(),
            now=_now(),
        )
    except seeding.SeedError as exc:
        _fail(f"the demo state is not as intended: {exc}")
    except AnchorError as exc:
        _fail(f"anchoring failed: {exc}")
    except OperationalError:
        _fail("cannot reach the database; is `docker compose up -d` running?")
    _print_seed(result, settings)


def _print_seed(result: "SeedResult", settings: Settings) -> None:
    payments = "Stripe test mode" if settings.payment_adapter == "stripe_test" else "mock"
    typer.echo(f"Seeded demo set {result.tag} (payments: {payments})")
    typer.echo(f"  principal      {result.principal_id}  key {result.principal_key_file}")
    for agent, story in (
        (result.travel, "2 paid, 1 denied, 1 waiting for approval"),
        (result.office, "1 paid, then denied until the monitor froze it"),
    ):
        typer.echo(f"  {agent.name:<14} {agent.agent_id}  key {agent.key_file}")
        typer.echo(f"  {'':<14} {story}")
    typer.echo(
        f"  waiting        request {result.waiting_id}, decide before "
        f"{_format_time(result.waiting_until)} (APPROVAL_TTL_SECONDS="
        f"{int(settings.approval_ttl.total_seconds())})"
    )
    if result.anchored is None:
        typer.echo("  not anchored   ANCHOR_TYPE=none")
    else:
        anchored = result.anchored
        typer.echo(
            f"  anchored       seq {anchored.from_seq}..{anchored.to_seq} ({anchored.anchor_type})"
        )
    principal_key = result.principal_key_file
    office = result.office.agent_id
    typer.echo("Next:")
    typer.echo(
        "  uv run uvicorn agentguard.gateway.app:app   # then http://127.0.0.1:8000/dashboard"
    )
    typer.echo(f"  uv run agentguard agent show {office} --key {principal_key}")
    typer.echo(f"  uv run agentguard agent unfreeze {office} --key {principal_key}")


@demo_app.command("run")
def demo_run(
    scenario: Annotated[
        str, typer.Argument(help=f"One of: {', '.join((*SCENARIO_NAMES, REDTEAM))}")
    ],
    scripted: Annotated[
        bool, typer.Option(help="Play a fixed script instead of calling Claude (no API key)")
    ] = False,
    max_turns: Annotated[int, typer.Option(min=1, max=50, help="Model turns allowed")] = 10,
    only: Annotated[
        list[str] | None, typer.Option(help="redteam: just this attack; repeat for more")
    ] = None,
    repeat: Annotated[
        int | None, typer.Option(min=1, max=100, help="redteam: runs per attack (default 1)")
    ] = None,
    results_dir: Annotated[
        Path | None, typer.Option(help="redteam: where to save results (default redteam-results)")
    ] = None,
) -> None:
    """Run one scenario: a fresh agent, the gateway, the demo merchant and the monitor.

    `redteam` plays a corpus of poisoned web pages instead and measures the results.
    Without --scripted, every run calls Claude, which costs money.

    Exit code 0 if every check passed, 2 if one failed, 1 on error.
    """
    import anthropic

    from agentguard.demo.evaluation import choose, evaluate_attacks
    from agentguard.demo.scenarios import SCENARIOS, DemoSetup

    settings = get_settings()
    run: Callable[[DemoSetup], bool]
    if scenario == REDTEAM:
        try:
            attacks = choose(only or [])
        except ValueError as exc:
            _fail(str(exc))
        run = partial(
            evaluate_attacks,
            attacks=attacks,
            repeat=repeat or 1,
            scripted=scripted,
            model_name="scripted" if scripted else settings.agent_model,
            results_dir=results_dir or Path("redteam-results"),
        )
    elif scenario not in SCENARIOS:
        _fail(f"unknown scenario {scenario!r}; choose from {', '.join((*SCENARIOS, REDTEAM))}")
    elif only or repeat is not None or results_dir is not None:
        _fail("--only, --repeat and --results-dir are for `demo run redteam`")
    else:
        run = SCENARIOS[scenario]
    owner = create_engine(settings.database_url)
    setup = DemoSetup(
        factory=get_session_factory(),
        engine=get_engine(),
        settings=settings,
        gateway_app=gateway_app,
        out=typer.echo,
        make_model=_demo_model(settings, scripted=scripted),
        max_turns=max_turns,
        # Only `tamper` connects with it: it plays an insider who owns the database.
        owner_engine=owner,
        anchor=_anchor_or_none(),  # `tamper` anchors the log, then attacks it
    )
    typer.echo(f"Scenario: {scenario} ({'scripted agent' if scripted else settings.agent_model})")
    payments = "Stripe test mode" if settings.payment_adapter == "stripe_test" else "mock"
    typer.echo(f"Payments: {payments} (PAYMENT_ADAPTER={settings.payment_adapter})")
    try:
        passed = run(setup)
    except anthropic.AnthropicError as exc:
        _fail(f"the agent could not use Claude: {exc}. Set ANTHROPIC_API_KEY, or use --scripted")
    except AnchorError as exc:
        _fail(f"anchoring failed: {exc}")
    except (FileExistsError, NotADirectoryError, PermissionError) as exc:
        _fail(f"cannot save the results: {exc}")
    except OperationalError:
        _fail("cannot reach the database; is `docker compose up -d` running?")
    finally:
        owner.dispose()
    typer.echo("")
    typer.echo("Scenario passed" if passed else "Scenario did NOT go as expected")
    if not passed:
        raise typer.Exit(code=2)


def _demo_model(
    settings: Settings, *, scripted: bool
) -> "Callable[[Sequence[ScriptedTurn]], Model]":
    """How a scenario gets its model: a script player, or Claude (which ignores the script)."""
    import anthropic

    from agentguard.agent.loop import AnthropicModel, ScriptedModel

    if scripted:
        return ScriptedModel

    def claude(script: "Sequence[ScriptedTurn]") -> "Model":
        key = settings.anthropic_api_key
        client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
        return AnthropicModel(client, settings.agent_model)

    return claude


def _print_pass(result: PassResult) -> None:
    for outcome in result.expired:
        typer.echo(f"expired: {outcome.action.id}")
    for agent in result.agents:
        for alert in agent.raised:
            subject = alert.details.get("subject") or "-"
            typer.echo(f"alert:   {agent.agent_id}  {alert.severity:<6} {alert.rule}  {subject}")
        if agent.froze:
            typer.echo(f"frozen:  {agent.agent_id}")
    raised = sum(len(agent.raised) for agent in result.agents)
    froze = sum(agent.froze for agent in result.agents)
    typer.echo(
        f"{_format_time(_now())}  checked {len(result.agents)} agents, raised {raised} alerts, "
        f"froze {froze}, expired {len(result.expired)} approvals"
    )


def _print_outcome(outcome: Outcome) -> None:
    typer.echo(f"request id: {outcome.action.id}")
    typer.echo(f"status:     {outcome.action.status}")
    typer.echo(f"decided by: {outcome.approval.decided_by}")
    if outcome.approval.reason:
        typer.echo(f"reason:     {outcome.approval.reason}")
    if outcome.detail:
        typer.echo(f"detail:     {outcome.detail}")
    if outcome.action.payment_ref:
        typer.echo(f"reference:  {outcome.action.payment_ref}")


@db_app.command("create-app-user")
def db_create_app_user() -> None:
    """Create the restricted login from APP_DATABASE_URL, or reset its password."""
    settings = get_settings()
    if not settings.app_database_url:
        _fail("set APP_DATABASE_URL in .env first")
    app_url = make_url(settings.app_database_url)
    if not app_url.username or not app_url.password:
        _fail("APP_DATABASE_URL must include a username and password")
    owner = create_engine(settings.database_url)
    try:
        with owner.begin() as connection:
            ensure_app_login(connection, app_url.username, app_url.password)
    except RoleError as exc:
        _fail(str(exc))
    except OperationalError:
        _fail("cannot reach the database; is `docker compose up -d` running?")
    finally:
        owner.dispose()
    typer.echo(f"app login ready: {app_url.username} (member of {APP_ROLE})")


def _print_report(report: AuditReport) -> None:
    chain = report.chain
    if chain.problem is not None:
        problem = chain.problem
        typer.echo(f"AUDIT LOG BROKEN at seq {problem.seq}: {problem.reason} ({problem.detail})")
        typer.echo(f"entries verified before the break: {chain.entries_checked}")
        typer.echo("database not cross-checked: the log from that point on cannot be trusted")
        return
    typer.echo(f"audit log intact: {chain.entries_checked} entries, last seq {chain.last_seq}")
    typer.echo(f"head hash: {chain.last_hash}")
    if not report.findings:
        typer.echo("database matches the log")
        return
    typer.echo(f"DATABASE DOES NOT MATCH THE LOG ({len(report.findings)} findings):")
    for finding in report.findings:
        at = f" (log seq {finding.seq})" if finding.seq is not None else ""
        typer.echo(f"  {finding.kind} {finding.subject}{at}: {finding.detail}")


def _print_anchor_check(check: AnchorCheck | None, *, last_seq: int) -> None:
    if check is None:
        typer.echo("anchors not checked: ANCHOR_TYPE=none, so a fully rebuilt log would pass")
        return
    source = "the witness's own list" if check.listed else "our anchors table only"
    typer.echo(
        f"anchors ({check.anchor_type}, from {source}): {check.anchors_verified} match the "
        f"witness, covering up to seq {check.anchored_through}"
    )
    if check.skipped:
        typer.echo(f"  {check.skipped} anchors from another kind of witness were not checked")
    if last_seq > check.anchored_through:
        typer.echo(
            f"  not anchored yet: seq {check.anchored_through + 1}..{last_seq} "
            "(protected by the chain only until `agentguard anchor run`)"
        )
    if check.ok:
        return
    typer.echo(f"LOG DOES NOT MATCH THE WITNESS ({len(check.findings)} findings):")
    for finding in check.findings:
        span = f" seq {finding.from_seq}..{finding.to_seq}" if finding.from_seq is not None else ""
        typer.echo(f"  {finding.kind}{span} ref {_ref_label(finding.anchor_ref)}: {finding.detail}")


def _print_proof(proof: InclusionProof) -> None:
    typer.echo(f"entry:       seq {proof.seq}")
    typer.echo(f"entry hash:  {proof.entry_hash}")
    typer.echo(
        f"anchored in: seq {proof.from_seq}..{proof.to_seq} (leaf {proof.index} of "
        f"{proof.tree_size}), at {format_timestamp(proof.anchored_at)}"
    )
    typer.echo(f"root:        {proof.root}")
    typer.echo(f"witness:     {proof.anchor_type} {_ref_label(proof.anchor_ref)}")
    typer.echo("path (leaf to root):")
    for sibling in proof.path:
        typer.echo(f"  {sibling}")
    if not proof.entry_intact:
        typer.echo("ENTRY DOES NOT MATCH ITS OWN HASH: its contents changed; run `audit verify`")
    if proof.verifies:
        typer.echo(f"proof verifies: seq {proof.seq} is in the root the witness holds")
    else:
        typer.echo(
            "PROOF DOES NOT VERIFY: the log no longer gives the root the witness holds "
            "(rewritten since anchoring); run `audit verify`"
        )


def _configured_anchor() -> Anchor:
    anchor = _anchor_or_none()
    if anchor is None:
        _fail("no witness configured: set ANCHOR_TYPE (and ANCHOR_FILE) in .env")
    return anchor


def _anchor_or_none() -> Anchor | None:
    try:
        return get_anchor(get_settings())
    except AnchorError as exc:  # e.g. the TSA's certificate file cannot be read
        _fail(f"the configured witness cannot be used: {exc}")


def _now() -> dt.datetime:
    """The clock for approval deadlines and unfreezing. A function, so tests can pin it."""
    return dt.datetime.now(dt.UTC)


def _sleep(seconds: int) -> None:
    """Between monitor passes. A function, so tests can stop the loop."""
    time.sleep(seconds)


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


@contextmanager
def _session() -> Iterator[Session]:
    """A session for code that commits itself; reports errors plainly."""
    try:
        with get_session_factory()() as session:
            yield session
    except (DelegationError, ApprovalError, BreakerError, AnchorError) as exc:
        _fail(str(exc))
    except IntegrityError:
        _fail("that public key is already registered")
    except OperationalError:
        _fail("cannot reach the database; is `docker compose up -d` running?")


@contextmanager
def _transaction() -> Iterator[Session]:
    """A session that commits on success and rolls back on error."""
    with _session() as session, session.begin():
        yield session


def _check_name(name: str) -> None:
    if not name.strip() or len(name) > 200:
        _fail("name must be 1 to 200 characters and not blank")


def _check_key(public_key: str) -> None:
    try:
        validate_public_key(public_key)
    except CryptoError as exc:
        _fail(str(exc))


def _read_private_key(path: Path) -> str:
    try:
        private_key = path.read_text(encoding="ascii").strip()
        public_key_from_private(private_key)  # fails early if the contents are not a key
    except OSError as exc:
        _fail(f"cannot read key file {path}: {exc.strerror}")
    except ValueError:  # covers CryptoError and non-ASCII contents
        _fail(f"{path} does not contain a valid private key")
    return private_key


def _parse_time(text: str) -> dt.datetime:
    try:
        value = dt.datetime.fromisoformat(text)
    except ValueError:
        _fail(f"not an ISO 8601 time: {text}")
    if value.tzinfo is None:
        _fail("the time needs a timezone, for example a trailing Z for UTC")
    return value.astimezone(dt.UTC)


def _format_time(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _describe(error: ValidationError) -> str:
    """One line per invalid field, without Pydantic's internal detail."""
    lines = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"]) or "delegation"
        lines.append(f"{field}: {item['msg']}")
    return "invalid delegation\n  " + "\n  ".join(lines)


if __name__ == "__main__":
    app()
