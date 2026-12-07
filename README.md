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
