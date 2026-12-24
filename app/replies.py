"""The latest café reply per batch, kept as data for the next negotiation turn (in memory).

Until cafés exist in the simulator and `b2b.reply.received` reaches this agent, replies arrive on POST /replies."""
import re

from pydantic import BaseModel, Field

TEXT_MAX = 1000
_TAG = re.compile(r"</?\s*cafe_message[^>]*>", re.IGNORECASE)


class CafeReply(BaseModel):
    batch_id: str
    cafe_id: str
    text: str = Field(max_length=4000)


_latest: dict[str, CafeReply] = {}


def clean(text: str) -> str:
    """Cut to TEXT_MAX and drop our delimiter tags, so café text cannot close its own data block."""
    return _TAG.sub("", text)[:TEXT_MAX].strip()


def put(reply: CafeReply) -> None:
    _latest[reply.batch_id] = reply.model_copy(update={"text": clean(reply.text)})


def get(batch_id: str) -> CafeReply | None:
    return _latest.get(batch_id)


def clear() -> None:
    _latest.clear()
