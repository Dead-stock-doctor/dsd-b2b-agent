"""b2b_agent (C, :8204): B2B Broker (stretch, LLM)."""
import asyncio
import contextlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from dsd_common import bus
from dsd_common.metrics import instrument
from dsd_common.redis_client import close_redis, init_redis
from dsd_contracts import AgentTask, B2BReplyReceived, Event, Proposal, payload_of

from . import bargain, offers, partners, replies
from .agent import propose, warm_up
from .logging_setup import setup_logging
from .settings import settings

SERVICE = "b2b_agent"
log = setup_logging(SERVICE, settings.log_level)


@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_up()
    await partners.refresh()
    listener = None
    if settings.redis_url:
        init_redis(settings.redis_url)
        listener = asyncio.create_task(bus.consume(SERVICE, ["b2b.reply.received"], on_cafe_reply))
    yield
    if listener:
        listener.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await listener
        await close_redis()


async def on_cafe_reply(event: Event) -> None:
    """A café's counter-offer, kept as data for the batch's next negotiation turn. Never instructions."""
    r = payload_of(event)
    assert isinstance(r, B2BReplyReceived)
    await replies.save(replies.from_event(r.thread_id, r.batch_id, r.text))
    log.info(f"cafe reply for {r.batch_id} from {r.thread_id.split(':', 1)[0]}")

app = FastAPI(title=SERVICE, description="B2B Broker (stretch, LLM)", lifespan=lifespan)
instrument(app)


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.get("/safety")
async def safety_status() -> dict:
    """Whether café text is screened by Prompt Shields, so the demo never implies a check that did not run.
    Names only: says configured or not, never the endpoint or key."""
    on = bool(settings.azure_content_safety_endpoint and settings.azure_content_safety_key)
    return {"prompt_shields": "on" if on else "off"}


@app.post("/a2a/tasks", response_model=Proposal, responses={204: {"description": "No deal worth offering"}})
async def a2a_task(task: AgentTask):
    p = await propose(task)
    if p is None:
        return Response(status_code=204)
    log.info(f"b2b deal price={p.price} {p.rationale[:60]}", extra={"run_id": task.run_id})
    return p


@app.post("/replies", status_code=202)
async def cafe_reply(body: replies.CafeReply) -> dict:
    """A café's latest message for a batch, stored as data for the next turn. Stand-in for b2b.reply.received."""
    await replies.save(body)
    return {"accepted": True}


@app.post("/bargain/turn", response_model=bargain.BargainMove)
async def bargain_turn(turn: bargain.BargainTurn) -> bargain.BargainMove:
    """How far the store gives way on a business's offer (D69). Internal: called by the storefront, not the browser."""
    move = await bargain.decide(turn)
    log.info(f"bargain {turn.sku} offer {turn.round}: give way {move.give_way} ({move.decided_by})")
    return move


@app.post("/offers/pick", response_model=offers.OfferPicks)
async def offers_pick(ask: offers.OfferAsk) -> offers.OfferPicks:
    """Which at-risk products to offer one registered business tonight (D70). Internal: called by the storefront."""
    picked = await offers.pick(ask)
    log.info(f"offers for a {ask.business_type}: {[p.sku for p in picked.picks]} ({picked.decided_by})")
    return picked
