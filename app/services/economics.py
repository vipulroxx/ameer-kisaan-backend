"""Rough per-acre economics used by the daily report's "expected harvest value" section.

These are planning estimates for Jharkhand, not promises: yields vary hugely with variety, water
and weather, and prices change every season. Edit them here when you have better local figures.

- price_per_q: Rs per quintal. Crops with a Minimum Support Price use the MSP announced by the
  Government of India (kharif 2025-26, rabi 2026-27); potato and tomato have no MSP, so a typical
  Jharkhand mandi price is used instead (volatile).
- yield_q_per_acre: typical farmer-field yield in Jharkhand, on the conservative side.
- cost_per_acre: typical paid-out cost of cultivation (seed, fertiliser, pesticide, hired labour,
  machine hire, irrigation), Rs per acre.
"""
ECONOMICS = {
    #            price_per_q, yield_q_per_acre, cost_per_acre, price basis
    "rice":      (2369, 12, 20000, "MSP 2025-26"),
    "maize":     (2400, 12, 16000, "MSP 2025-26"),
    "madua":     (4886, 5, 8000, "MSP 2025-26"),
    "arhar":     (8000, 4, 12000, "MSP 2025-26"),
    "urad":      (7800, 2.5, 9000, "MSP 2025-26"),
    "groundnut": (7263, 6, 18000, "MSP 2025-26"),
    "wheat":     (2585, 10, 18000, "MSP 2026-27"),
    "chana":     (5875, 5, 12000, "MSP 2026-27"),
    "mustard":   (6200, 4, 10000, "MSP 2026-27"),
    "potato":    (1200, 80, 60000, "typical mandi price"),
    "tomato":    (1500, 100, 70000, "typical mandi price"),
}
NOTE = ("Estimates: typical Jharkhand yields x MSP (or typical mandi price) minus typical cost of cultivation. "
        "Real results vary with variety, water, weather and the price on the day of sale.")


def estimate(crop: str, acres: float) -> dict | None:
    row = ECONOMICS.get(crop)
    if not row:
        return None
    price, yld, cost, basis = row
    qty = acres * yld
    value = qty * price
    return {"quintals": round(qty, 1), "grossRs": round(value), "costRs": round(acres * cost),
            "netRs": round(value - acres * cost), "pricePerQ": price, "yieldPerAcre": yld, "priceBasis": basis}
