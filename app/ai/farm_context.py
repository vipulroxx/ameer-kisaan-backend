"""The farmer's own records, as one short read-only summary Kisaan AI can answer from.

Security:
  * built server-side for the signed-in user only (no user id ever comes from the model or the request);
  * read-only: nothing here writes, and the model gets no tool that can change data;
  * no identity data: never name, email, phone or Farmer ID. Free text the farmer typed (crop variety,
    item names, report text) is shortened and PII-redacted, and the summary goes in a <source> block,
    which the system prompt treats as data, never as instructions;
  * cost: no extra AI request. It is a few hundred characters added to the one prompt.
"""
import logging
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

from boto3.dynamodb.conditions import Key

from app.ai import guardrails
from app.db.dynamo import table
from app.services import crop_calendar as cal

log = logging.getLogger("farm_context")

# Questions about the farmer's own records ("my crops", "मेरा भंडार", "how much rice do I have").
PERSONAL = re.compile(
    r"\b(my|mine|our|i have|do i|did i|should i|me)\b|मेरा|मेरी|मेरे|मुझे|हमारा|हमारी|हमारे|मैंने|"
    r"\b(stock|inventory|store[d]?|report(s|ed)?|complaint|harvest|kat[aā]i)\b|भंडार|स्टॉक|शिकायत|कटाई|रिपोर्ट",
    re.I)
MAX_CYCLES, MAX_ITEMS, MAX_REPORTS = 8, 12, 5


def _clean(text, n=40) -> str:
    text = re.sub(r"[<>\[\]{}]", "", str(text or ""))
    return guardrails.redact_pii(text)[0][:n].strip()


def _query(name: str, user_id: str) -> list[dict]:
    return table(name).query(KeyConditionExpression=Key("owner_id").eq(user_id)).get("Items", [])


def _crops(user_id: str, today: date) -> list[str]:
    lines = []
    items = sorted(_query("crops", user_id), key=lambda i: i["created_at"], reverse=True)[:MAX_CYCLES]
    for it in items:
        try:
            crop = cal.get_crop(it["crop"])
        except cal.CalendarError:
            continue
        sown = date.fromisoformat(it["sown_on"])
        a = cal.analyse(it["crop"], sown, it.get("stages", []), today)
        done = [r for r in a["stages"] if r.get("observedOn")]
        nxt = next((r for r in a["stages"] if not r.get("observedOn")), None)
        harvest = crop["stages"][-1]
        line = (f"- {crop['en']}{' (' + _clean(it.get('variety')) + ')' if it.get('variety') else ''}: "
                f"{float(it['area_acres']):g} acre, sown {sown:%d %b %Y}, day {(today - sown).days}, "
                f"{len(done)}/{len(a['stages'])} stages recorded")
        if nxt:
            line += (f"; next stage {nxt['name']['en']} usually {sown + timedelta(days=nxt['start']):%d %b}"
                     f"–{sown + timedelta(days=nxt['end']):%d %b} ({nxt['status']})")
        line += f"; harvest usually {sown + timedelta(days=harvest.start):%d %b}–{sown + timedelta(days=harvest.end):%d %b %Y}"
        late = [r["name"]["en"] for r in a["stages"] if r["status"] in ("overdue", "needs_photo_check")]
        if late:
            line += f"; needs attention: {', '.join(late)}"
        lines.append(line)
    return lines


def _inventory(user_id: str) -> list[str]:
    items = _query("inventory", user_id)
    if not items:
        return []
    totals = defaultdict(lambda: defaultdict(float))
    value = 0.0
    for it in items:
        q, p = float(it["quantity"]), float(it["price"])
        totals[it.get("category", "produce")][it.get("unit", "kg")] += q
        value += q * p
    lines = [f"- {len(items)} items, total value about Rs {value:,.0f}"]
    for cat, units in sorted(totals.items()):
        lines.append(f"- {cat}: " + ", ".join(f"{q:g} {u}" for u, q in units.items()))
    for it in sorted(items, key=lambda i: i["updated_at"], reverse=True)[:MAX_ITEMS]:
        lines.append(f"  - {_clean(it['product_name'])} ({_clean(it['variety'])}, {it.get('category', 'produce')}): "
                     f"{float(it['quantity']):g} {it.get('unit', 'kg')} at Rs {float(it['price']):g}/{it.get('unit', 'kg')}"
                     + (f", harvested {it['harvest_date']}" if it.get("harvest_date") else ""))
    return lines


def _reports(user_id: str) -> list[str]:
    items = sorted(_query("reports", user_id), key=lambda r: r.get("created_at", ""), reverse=True)
    if not items:
        return []
    counts = defaultdict(int)
    for r in items:
        counts[r["status"]] += 1
    lines = ["- " + ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in counts.items())]
    for r in items[:MAX_REPORTS]:
        reply = f"; officer: {_clean(r['admin_note'], 120)}" if r.get("admin_note") else ""
        lines.append(f"  - {_clean(r['crop'])}, {r['category'].replace('_', ' ')}, {r['severity']}, {r['status'].replace('_', ' ')}"
                     f" ({str(r.get('created_at', ''))[:10]}){reply}")
    return lines


def summary(user_id: str, profile: dict | None = None, today: date | None = None) -> str:
    """The farmer's records as plain text, or "" when there is nothing (or it cannot be read)."""
    today = today or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()  # India time
    try:
        parts = []
        crops = _crops(user_id, today)
        if crops:
            parts += ["Crops in the field (from My crops):", *crops]
        stock = _inventory(user_id)
        if stock:
            parts += ["Stock (from My stock):", *stock]
        reports = _reports(user_id)
        if reports:
            parts += ["Problem reports sent to officers:", *reports]
        if not parts:  # the usual crops alone are already in the system prompt
            return ""
        grows = [_clean(c, 30) for c in (profile or {}).get("preferred_crops", [])[:8]]
        if grows:
            parts.append("Usually grows: " + ", ".join(grows))
        return "\n".join(parts)[:2500]
    except Exception:  # noqa: BLE001 - the farm summary is a bonus; never fail the question over it
        log.warning("could not build the farm summary", exc_info=True)
        return ""


def is_personal(question: str) -> bool:
    return bool(PERSONAL.search(question))
