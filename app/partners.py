"""Partner cafés and kitchens that buy in bulk. The simulator has no cafés yet, so they are fixed here."""
PARTNERS: dict[str, dict] = {
    "cafe_brewhouse": {"name": "Brewhouse Café", "buys": ["dairy", "bakery"], "max_qty": 60},
    "kitchen_annapurna": {"name": "Annapurna Cloud Kitchen", "buys": ["produce", "dairy", "pantry"], "max_qty": 80},
    "bakery_crumbs": {"name": "Crumbs Bakery", "buys": ["dairy"], "max_qty": 40},
    "canteen_techpark": {"name": "Tech Park Canteen", "buys": ["produce", "bakery", "ready_meals"], "max_qty": 100},
}


def for_category(category: str) -> dict[str, dict]:
    return {k: v for k, v in PARTNERS.items() if category in v["buys"]}
