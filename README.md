# AgentGuard

A trust layer for AI agents that spend money on someone's behalf: signed delegations,
a policy gateway the agent cannot bypass, a tamper-evident audit log, and monitoring.

> Work in progress. Test modes only.

## Quickstart (development)

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```sh
cp .env.example .env
docker compose up -d
uv run alembic upgrade head
uv run agentguard db create-app-user   # restricted login the app connects as
uv run pytest
uv run uvicorn agentguard.gateway.app:app --reload   # GET http://127.0.0.1:8000/health
uv run agentguard --help
```

## Make a test payment

With the gateway running (above), set up a principal, an agent and a delegation, then pay
as the agent. Payments go to the built-in mock provider; no money moves.

```sh
uv run agentguard keys new principal.key          # prints the principal's public key
uv run agentguard keys new agent.key              # prints the agent's public key
uv run agentguard principal create --name Asha --public-key <principal public key>
uv run agentguard agent create --principal-id <id> --name booker --public-key <agent public key>
uv run agentguard delegation issue --agent-id <agent id> --key principal.key \
  --cap-minor 10000 --currency USD --period week --merchant trains.example \
  --purpose travel --approval-threshold-minor 5000

uv run agentguard agent pay --agent-id <agent id> --key agent.key --delegation-id <id> \
  --merchant trains.example --amount-minor 2000 --currency USD --purpose travel
```

`agent pay` signs the request with the agent's key and sends it to the gateway, which
decides. It exits 0 if the payment was made, 2 if it was not (denied, waiting for
approval, or declined), and 1 if the request was refused or the gateway is unreachable.
