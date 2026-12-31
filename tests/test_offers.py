"""D70: the agent picks which at-risk products to offer a registered business; code checks every pick."""
from fastapi.testclient import TestClient

from app import offers
from app.main import app

ITEMS = [
    {"sku": "MILK-1L", "name": "Toned milk 1 L", "category": "dairy", "hours_left": 6, "packs_left": 3, "pack_size": 12},
    {"sku": "BREAD-WHT", "name": "White bread", "category": "bakery", "hours_left": 20, "packs_left": 4, "pack_size": 6},
    {"sku": "CHICKEN-500", "name": "Chicken 500 g", "category": "meat", "hours_left": 10, "packs_left": 2,
     "pack_size": 4},
    {"sku": "SALAD-200", "name": "Salad mix", "category": "produce", "hours_left": 30, "packs_left": 5, "pack_size": 8},
]


def ask(**change):
    return offers.OfferAsk(**({"business_type": "cafe", "past_skus": ["BREAD-WHT"], "items": ITEMS} | change))


class FakeModel:
    def __init__(self, out):
        self.out, self.prompts = out, []

    async def ainvoke(self, messages, config=None):
        self.prompts.append(messages[1][1])
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def use_model(monkeypatch, picks, lessons_used=()):
    out = picks if isinstance(picks, Exception) else offers._ModelPicks(
        picks=[offers._ModelPick(**p) for p in picks], lessons_used=list(lessons_used))
    fake = FakeModel(out)
    monkeypatch.setattr(offers, "configured", lambda: True)
    monkeypatch.setattr(offers, "_structured", lambda: fake)

    async def found(category):
        return [{"lesson_id": f"L-{category}", "situation": category, "advice": "open early"}]
    monkeypatch.setattr(offers, "lessons_for", found)
    return fake


async def test_rules_offer_what_a_cafe_buys_past_purchases_first_then_soonest():
    got = await offers.pick(ask())
    assert got.decided_by == "rules"
    assert [p.sku for p in got.picks] == ["BREAD-WHT", "MILK-1L", "SALAD-200"]  # no meat for a cafe
    assert [p.give_way for p in got.picks] == [offers.RULES_OPENING, 0.45, offers.RULES_OPENING]  # milk goes in 6 h
    assert all(p.packs <= 2 for p in got.picks)


async def test_nothing_at_risk_means_no_offers():
    assert (await offers.pick(ask(items=[]))).picks == []


async def test_the_models_picks_are_checked(monkeypatch):
    use_model(monkeypatch, [
        {"sku": "MILK-1L", "packs": 99, "give_way": 0.9, "pitch": "Perfect for your lattes."},
        {"sku": "MILK-1L", "packs": 1, "give_way": 0.1, "pitch": "again"},       # the same product twice
        {"sku": "CAVIAR", "packs": 1, "give_way": 0.1, "pitch": "not for sale"},  # not offered to it
        {"sku": "BREAD-WHT", "packs": 0, "give_way": -1, "pitch": "Only 4 left!"},
        {"sku": "SALAD-200", "packs": 2, "give_way": 0.2, "pitch": "Fresh greens."},
        {"sku": "CHICKEN-500", "packs": 1, "give_way": 0.2, "pitch": "A fourth pick."},
    ], lessons_used=["L-dairy", "L-invented"])
    got = await offers.pick(ask())
    assert got.decided_by == "agent" and got.lessons_used == ["L-dairy"]
    assert [(p.sku, p.packs, p.give_way, p.pitch) for p in got.picks] == [
        ("MILK-1L", 3, offers.MAX_OPENING, "Perfect for your lattes."),  # packs and share kept in bounds
        ("BREAD-WHT", 1, 0.3, ""),  # a pitch with a number is dropped; 20 hours left: opens at least 0.3 of the way
        ("SALAD-200", 2, 0.2, "Fresh greens."),
    ]


async def test_the_prompt_carries_the_business_type_and_past_codes_only(monkeypatch):
    fake = use_model(monkeypatch, [])
    await offers.pick(ask())
    assert "BUSINESS_TYPE: cafe" in fake.prompts[0] and "BREAD-WHT" in fake.prompts[0] and "L-dairy" in fake.prompts[0]


async def test_a_failing_model_falls_back_to_the_rules(monkeypatch):
    use_model(monkeypatch, TimeoutError("slow"))
    got = await offers.pick(ask(business_type="hotel"))
    assert got.decided_by == "rules" and "CHICKEN-500" in [p.sku for p in got.picks]


def test_the_opening_is_firmer_the_sooner_the_food_must_go():
    assert [offers.firm(h) for h in (3, 12, 13, 24, 30, 48, 60)] == [0.45, 0.45, 0.3, 0.3, 0.2, 0.2, 0.0]
    assert all(share <= offers.MAX_OPENING for _, share in offers.FIRM_OPENING)


async def test_lessons_from_offers_come_before_the_shelfs(monkeypatch):
    fake = use_model(monkeypatch, [])
    await offers.pick(ask())
    prompt = fake.prompts[0]
    assert prompt.index("L-b2b:bakery") < prompt.index('"L-bakery"')


def test_endpoint():
    with TestClient(app) as c:
        r = c.post("/offers/pick", json={"business_type": "cafe", "past_skus": [], "items": ITEMS})
        assert r.status_code == 200 and len(r.json()["picks"]) == 3
        assert c.post("/offers/pick", json={"business_type": "cafe", "items": [ITEMS[0] | {"packs_left": 0}]}
                      ).status_code == 422
