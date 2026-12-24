"""Partner cafés and kitchens that buy in bulk, from the simulator's GET /partners (D46). The fixed table is the
fallback when it cannot be reached."""
import logging

import httpx

from .settings import settings

log = logging.getLogger(__name__)

PARTNERS: dict[str, dict] = {
    "cafe_brewhouse": {"name": "Brewhouse Café", "buys": ["dairy", "bakery"], "max_qty": 60},
    "kitchen_annapurna": {"name": "Annapurna Cloud Kitchen", "buys": ["produce", "dairy", "pantry"], "max_qty": 80},
    "bakery_crumbs": {"name": "Crumbs Bakery", "buys": ["dairy"], "max_qty": 40},
    "canteen_techpark": {"name": "Tech Park Canteen", "buys": ["produce", "bakery", "ready_meals"], "max_qty": 100},
}


_FIXED = dict(PARTNERS)


async def refresh() -> bool:
    """Load the simulator's partners into PARTNERS; keep the fixed ones if it does not answer properly."""
    try:
        async with httpx.AsyncClient(base_url=settings.simulator_url, timeout=5) as c:
            r = await c.get("/partners")
            r.raise_for_status()
            loaded = {k: {"name": str(v["name"]), "buys": list(v["buys"]), "max_qty": int(v["max_qty"])}
                      for k, v in r.json().items()}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        log.warning(f"partners from the simulator unavailable ({type(e).__name__}); using the fixed ones")
        return False
    if loaded:
        PARTNERS.clear()
        PARTNERS.update(loaded)
    return bool(loaded)


def for_category(category: str) -> dict[str, dict]:
    return {k: v for k, v in PARTNERS.items() if category in v["buys"]}
