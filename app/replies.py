"""The latest café reply per batch, kept as data for the next negotiation turn.

They come from the simulator's cafés as `b2b.reply.received` (thread_id "<partner>:<batch_id>", D46), or on
POST /replies for a demo. `save` also writes the reply to Redis (D58), because the bus hands each event to this
service once: kept only in memory, a restart between the café's answer and the batch's next run lost the thread,
and the next turn opened again from scratch. `load` falls back to Redis after a restart.
"""
import logging
import re

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)
TEXT_MAX = 1000
KEY = "b2b:reply:{batch_id}"
KEEP_S = 3 * 24 * 3600  # a thread outlives any batch on sale
_TAG = re.compile(r"</?\s*cafe_message[^>]*>", re.IGNORECASE)


class CafeReply(BaseModel):
    batch_id: str
    cafe_id: str
    text: str = Field(max_length=4000)


_latest: dict[str, CafeReply] = {}
_memory_only: set[str] = set()  # replies Redis did not take: memory is their only copy


def clean(text: str) -> str:
    """Drop our delimiter tags until none is left (one pass can join the pieces of a nested tag into a new one), then
    cut to TEXT_MAX, so café text cannot close its own data block."""
    while (stripped := _TAG.sub("", text)) != text:
        text = stripped
    return text[:TEXT_MAX].strip()


def from_event(thread_id: str, batch_id: str, text: str) -> CafeReply:
    partner = thread_id.split(":", 1)[0]
    return CafeReply(batch_id=batch_id, cafe_id=partner, text=text[:4000])


def put(reply: CafeReply) -> None:
    _latest[reply.batch_id] = reply.model_copy(update={"text": clean(reply.text)})


def get(batch_id: str) -> CafeReply | None:
    return _latest.get(batch_id)


def clear() -> None:
    _latest.clear()
    _memory_only.clear()


def _redis():
    """The process's Redis client, or None when this agent runs without Redis (REDIS_URL empty)."""
    from dsd_common.redis_client import get_redis

    from .settings import settings
    return get_redis() if settings.redis_url else None


async def save(reply: CafeReply) -> None:
    """Keep the reply in memory and in Redis. Redis being down only costs the thread after a restart."""
    put(reply)
    if (r := _redis()) is None:
        return
    try:
        await r.set(KEY.format(batch_id=reply.batch_id), _latest[reply.batch_id].model_dump_json(), ex=KEEP_S)
        _memory_only.discard(reply.batch_id)
    except Exception as e:
        _memory_only.add(reply.batch_id)
        log.warning(f"café reply for {reply.batch_id} kept in memory only ({type(e).__name__})")


async def load(batch_id: str) -> CafeReply | None:
    """The latest reply for the batch. With Redis, Redis decides: a reply it no longer has (a store reset deletes
    `b2b:reply:*`, or it expired) is dropped from memory too, so a new run never negotiates from an old run's
    answer. Memory alone is used without Redis, or when Redis cannot be read."""
    if (r := _redis()) is None:
        return get(batch_id)
    try:
        raw = await r.get(KEY.format(batch_id=batch_id))
    except Exception as e:
        log.warning(f"café reply for {batch_id} read from memory, Redis failed ({type(e).__name__})")
        return get(batch_id)
    if raw is None:
        if batch_id in _memory_only:
            return get(batch_id)
        _latest.pop(batch_id, None)
        return None
    reply = CafeReply.model_validate_json(raw)
    put(reply)
    return _latest[batch_id]
