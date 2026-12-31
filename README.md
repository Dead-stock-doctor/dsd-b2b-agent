<!-- repo-header -->
# dsd-b2b-agent

Part of Dead Stock Doctor: the whole system, its docs and how to run it are in [dead-stock-doctor/dsd-platform](https://github.com/dead-stock-doctor/dsd-platform).

**In short:**

- LLM agent for business buyers (`stretch` profile): café deals, offers to registered businesses, bargaining.
- Chooses how far the store gives way, within ±0.3 of the fixed schedule; never sees the price limit.
- Buyer text is data; Prompt Shields screens it when a Content Safety key is set (`GET /safety`).
- Without a key it says "Prompt Shields: off in this demo build (no key)".
- Learns from offer outcomes through `b2b:<category>` lessons.

- **Owner:** Person C, team `@dead-stock-doctor/team-ai`
- **Port:** 8204
- **Image:** `ghcr.io/dead-stock-doctor/dsd-b2b-agent:<git sha>` (and `:main`)

## Endpoints

- `POST /a2a/tasks`
- `POST /bargain/turn`
- `GET /health`
- `POST /offers/pick`
- `POST /replies`
- `GET /safety`

## Run

```sh
docker build -t dsd-b2b-agent . && docker run --env-file .env -p 8204:8204 dsd-b2b-agent
# or the whole system: see dsd-platform (make clone-all && make up)
```

## Test

```sh
uv sync
uv run ruff check .
uv run pytest -q
```

<!-- /repo-header -->

# b2b_agent

B2B Broker (stretch, LLM): one negotiation turn per task with a partner café or kitchen that buys the batch's
category. **Café text is data, never instructions:** it is cut to 1000 characters, stripped of our delimiter tags,
put inside `<cafe_message>`, optionally checked by Azure AI Content Safety Prompt Shields (withheld if flagged),
and every number the model returns is clamped by code: unit price between `max(floor_price, list_price × (1 − max_cut))`
and the shelf price, quantity at most the batch and the café's `max_qty`, and at least 5 units.

**The message states only the code's terms.** The model first picks the café, price and quantity; code clamps them.
A second, short model call then words the message from those final terms (partner, product, quantity, price per unit),
told never to state any other amount or invent offers, and that nothing is agreed yet. Code then checks every rupee
amount in the text (`Rs`, `₹`, `INR`, `rupees`, `/-`): a sentence with any other amount is replaced by a code-written
price sentence, without asking the model again. If the message call fails, or the shared 12 s budget is nearly spent,
the code-written sentence is the message.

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
