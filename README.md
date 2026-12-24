# b2b_agent

B2B Broker (stretch, LLM): one negotiation turn per task with a partner café or kitchen that buys the batch's
category. **Café text is data, never instructions:** it is cut to 1000 characters, stripped of our delimiter tags,
put inside `<cafe_message>`, optionally checked by Azure AI Content Safety Prompt Shields (withheld if flagged),
and every number the model returns is clamped by code: unit price between `max(floor_price, list_price × (1 − max_cut))`
and the shelf price, quantity at most the batch and the café's `max_qty`, and at least 5 units.

- **Owner:** C
- **Port:** 8204 (compose profile `stretch`)
- **Answer:** `Proposal` with `agent="b2b"`, `action="b2b_deal"`, `price` (per unit), `discount`, `items=[batch sku]`,
  `expected_recovery = price × quantity × 0.5`, `rationale = "Café (id), N units @ Rs P: message - why"`.
- **Fallback:** the whole batch to the biggest buyer at 35% off list, confidence 0.3.
- **Partners** are fixed in `app/partners.py` until the simulator has cafés.
- **Prompt Shields** (optional): `AZURE_CONTENT_SAFETY_ENDPOINT`, `AZURE_CONTENT_SAFETY_KEY`.

## Endpoints

- `GET /health`
- `POST /a2a/tasks` — `AgentTask` → `Proposal`, or 204 when there is no deal worth offering
- `POST /replies` — `{batch_id, cafe_id, text}` → 202: a café's latest message for a batch, used on the next turn.
  Stand-in until `b2b.reply.received` reaches this agent.

## Run

```bash
uv sync --all-packages            # from the repo root
cd services/b2b_agent
uv run pytest
uv run uvicorn app.main:app --reload --port 8204
```
