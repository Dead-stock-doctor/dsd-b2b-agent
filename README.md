# b2b_agent

B2B Broker (stretch, LLM).

- **Owner:** C
- **Port:** 8204 (compose profile `stretch`)

## Endpoints

- `GET /health`
- `POST /a2a/tasks` — `AgentTask` → `Proposal`, or 204 (stub: always 204)

Stub endpoints answer **501** `{"todo": "C"}`; request and response models come from `dsd_contracts.api` (see `docs/spec/03-http-apis.md`).

## Run

```bash
uv sync --all-packages            # from the repo root
cd services/b2b_agent
uv run pytest
uv run uvicorn app.main:app --reload --port 8204
```
