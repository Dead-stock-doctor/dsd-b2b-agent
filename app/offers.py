"""Offers to a registered business (D70): the agent picks which at-risk products to offer it tonight, and how.

storefront asks when an approved business opens the portal in the night window. It sends the business's type, what it
ordered before (product codes only, no names or contacts) and the products close to their date. The agent answers up
to MAX_PICKS offers: a product, how many packs, how far towards the store's limit the opening price goes (at most
MAX_OPENING, so there is room left to bargain) and one sentence of pitch without numbers. storefront turns each into a
deal at a price it works out itself, never below its limit; the business can take it, bargain over it, or ignore it.
"""
import asyncio
import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from .bargain import clean_angle, configured, lessons_for
from .settings import settings
from .tracing import trace_config

log = logging.getLogger(__name__)

MAX_PICKS = 3
MAX_OPENING = 0.6  # the opening offer goes at most this far to the limit, so there is room left to bargain (D72)
RULES_OPENING = 0.3
# D72: offers that saved a business little were ignored, so the opening goes at least this far towards the limit,
# further the sooner the food must go. (hours left at most, least share)
FIRM_OPENING = ((12, 0.45), (24, 0.3), (48, 0.2))
MAX_PACKS = 20
LLM_TIMEOUT_S = 8
# What each kind of business usually buys, for the rules when the model does not answer.
BUYS = {"cafe": ("dairy", "bakery", "produce"), "hotel": ("dairy", "bakery", "produce", "meat"),
        "home": ("dairy", "produce", "bakery"), "grocery": (), "wholesale": ()}  # (): anything


class AtRisk(BaseModel):
    sku: str = Field(max_length=40)
    name: str = Field(max_length=120)
    category: str = Field(max_length=40)
    hours_left: float
    packs_left: int = Field(ge=1)
    pack_size: int = Field(ge=1)


class OfferAsk(BaseModel):
    business_type: str = Field(max_length=40)
    past_skus: list[str] = Field(default_factory=list, max_length=50)
    items: list[AtRisk] = Field(max_length=40)


class Pick(BaseModel):
    sku: str
    packs: int = Field(ge=1)
    give_way: float = Field(ge=0, le=MAX_OPENING)
    pitch: str = ""


class OfferPicks(BaseModel):
    picks: list[Pick]
    decided_by: Literal["agent", "rules"]
    lessons_used: list[str] = Field(default_factory=list)


class _ModelPick(BaseModel):
    sku: str
    packs: int
    give_way: float = Field(description=f"0 to {MAX_OPENING}: how far towards the store's lowest price to open")
    pitch: str = Field(description="One friendly sentence for this business. No numbers or prices.")


class _ModelPicks(BaseModel):
    picks: list[_ModelPick] = Field(description=f"At most {MAX_PICKS} offers; none if nothing suits this business")
    lessons_used: list[str] = Field(description="lesson_id of each lesson that changed a pick; empty if none")


SYSTEM = (
    "You offer a grocery store's food that is close to its date to one registered business customer, before it is "
    f"wasted. Choose at most {MAX_PICKS} products from ITEMS that suit BUSINESS_TYPE, preferring what it bought before "
    "(PAST) and what must go soonest. For each, choose packs (what this business could use; not more than are left), "
    f"GIVE_WAY from 0 to {MAX_OPENING} (how far towards the store's lowest price to open; open further when the food must "
    "go within hours) and PITCH, one friendly sentence without numbers or prices. Open firmly: an offer that saves "
    "the business little is ignored and the food is wasted. Weigh the LESSONS: those about B2B offers say what this "
    "kind of business took, at what discount, and what it ignored. Offer nothing rather than something the business "
    "would not use."
)

_model = None


def _structured():
    global _model
    if _model is None:
        from langchain_openai import AzureChatOpenAI
        _model = AzureChatOpenAI(
            azure_endpoint=settings.azure_openai_endpoint, api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version, azure_deployment=settings.azure_openai_chat_mini,
            temperature=settings.agent_temperature, timeout=LLM_TIMEOUT_S, max_retries=0,
        ).with_structured_output(_ModelPicks)
    return _model


def firm(hours_left: float) -> float:
    """The least share of the way to the limit an opening offer goes for food with this many hours left."""
    return next((share for hours, share in FIRM_OPENING if hours_left <= hours), 0.0)


def rules(ask: OfferAsk) -> list[Pick]:
    """The soonest-to-go products this kind of business usually buys, two packs each."""
    wanted = BUYS.get(ask.business_type, ())
    fits = [i for i in ask.items if not wanted or i.category in wanted]
    fits.sort(key=lambda i: (i.sku not in ask.past_skus, i.hours_left))
    return [Pick(sku=i.sku, packs=min(2, i.packs_left), give_way=max(RULES_OPENING, firm(i.hours_left)),
                 pitch=f"Our {i.name.lower()} needs a home tonight, and it suits a {ask.business_type} like yours.")
            for i in fits[:MAX_PICKS]]


def checked(ask: OfferAsk, picks: list[_ModelPick]) -> list[Pick]:
    """Only products that were offered, once each, at most MAX_PICKS, with every number in bounds."""
    items, out = {i.sku: i for i in ask.items}, []
    for p in picks:
        item = items.get(p.sku)
        if item is None or any(o.sku == p.sku for o in out):
            continue
        out.append(Pick(sku=p.sku, packs=max(1, min(p.packs, item.packs_left, MAX_PACKS)),
                        give_way=round(min(MAX_OPENING, max(firm(item.hours_left), p.give_way)), 3),
                        pitch=clean_angle(p.pitch)))
    return out[:MAX_PICKS]


async def pick(ask: OfferAsk) -> OfferPicks:
    if not ask.items:
        return OfferPicks(picks=[], decided_by="rules")
    if not configured():
        return OfferPicks(picks=rules(ask), decided_by="rules")
    try:
        categories = sorted({i.category for i in ask.items})
        # D72: what offers taught first (category "b2b:<category>"), then the shelf's lessons for the food
        offers_taught = [x for c in categories for x in await lessons_for(f"b2b:{c}")]
        lessons = (offers_taught + [x for c in categories for x in await lessons_for(c)])[:8]
        prompt = (f"BUSINESS_TYPE: {ask.business_type}\nPAST: {json.dumps(ask.past_skus[:20])}\n"
                  f"ITEMS: {json.dumps([i.model_dump() for i in ask.items])}\nLESSONS: {json.dumps(lessons)}")
        out = await asyncio.wait_for(_structured().ainvoke(
            [("system", SYSTEM), ("human", prompt)], config=trace_config("offers", "b2b_agent")), timeout=LLM_TIMEOUT_S)
    except Exception as e:
        log.warning(f"offers: model failed ({type(e).__name__}); the rules pick")
        return OfferPicks(picks=rules(ask), decided_by="rules")
    known = {x["lesson_id"] for x in lessons}
    return OfferPicks(picks=checked(ask, out.picks), decided_by="agent",
                      lessons_used=[x for x in out.lessons_used if x in known])
