"""The latest café reply per batch, kept as data for the next negotiation turn (in memory).

They come from the simulator's cafés as `b2b.reply.received` (thread_id "<partner>:<batch_id>", D46), or on
POST /replies for a demo."""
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
