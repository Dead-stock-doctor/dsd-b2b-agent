"""b2b_agent (C, :8204): B2B Broker (stretch, LLM)."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from dsd_contracts import AgentTask, Proposal

from . import replies
from .agent import propose, warm_up
from .logging_setup import setup_logging
from .settings import settings

SERVICE = "b2b_agent"
log = setup_logging(SERVICE, settings.log_level)


@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_up()
    yield

app = FastAPI(title=SERVICE, description="B2B Broker (stretch, LLM)", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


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
    replies.put(body)
    return {"accepted": True}
