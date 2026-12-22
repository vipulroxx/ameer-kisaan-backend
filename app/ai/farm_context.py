"""The farmer's own records, shown to them by Kisaan AI without any AI model reading them.

Security:
  * these records are never sent to an outside AI provider or search service. agent.answer adds this text to
    the reply after the model has finished, so no model can leak or misuse it, however it is attacked;
  * built server-side for the signed-in user only (no user id ever comes from the model or the request);
  * read-only, and no identity data: never name, email, phone or Farmer ID.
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
    if guardrails.looks_like_injection(text):
        return "(text removed)"
    return guardrails.redact_pii(text)[0][:n].strip()


def _query(name: str, user_id: str) -> list[dict]:
    return table(name).query(KeyConditionExpression=Key("owner_id").eq(user_id)).get("Items", [])


HI = {
    "produce": "उपज", "seed": "बीज", "fertiliser": "खाद", "pesticide": "कीटनाशक", "equipment": "उपकरण", "other": "अन्य",
    "kg": "किलो", "quintal": "क्विंटल", "tonne": "टन", "litre": "लीटर", "piece": "नग", "packet": "पैकेट",
    "open": "खुली", "in_review": "जाँच में", "resolved": "हल हुई", "rejected": "अस्वीकृत",
    "low": "कम", "medium": "मध्यम", "high": "ज़्यादा", "critical": "बहुत गंभीर",
    "pest": "कीट", "disease": "फसल रोग", "weather": "मौसम", "soil_climate": "मिट्टी", "tools": "औज़ार", "transport": "ढुलाई",
    "economic": "पैसा और भाव", "local_people": "स्थानीय लोग", "biohazard": "रसायन", "bribery": "रिश्वत",
    "natural_calamity": "प्राकृतिक आपदा", "wildfire": "आग", "forest": "जंगल",
}
MONTHS_HI = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर")


def _word(key: str, lang: str) -> str:
    return HI.get(key, key) if lang == "hi" else str(key).replace("_", " ")


def _day(d: date, lang: str) -> str:
    return f"{d.day} {MONTHS_HI[d.month - 1]} {d.year}" if lang == "hi" else f"{d:%d %b %Y}"


def _crops(user_id: str, today: date, lang: str) -> list[str]:
    lines, hi = [], lang == "hi"
    items = sorted(_query("crops", user_id), key=lambda i: i["created_at"], reverse=True)[:MAX_CYCLES]
    for it in items:
        try:
            crop = cal.get_crop(it["crop"])
        except cal.CalendarError:
            continue
        sown = date.fromisoformat(it["sown_on"])
        a = cal.analyse(it["crop"], sown, it.get("stages", []), today)
        nxt = next((r for r in a["stages"] if not r.get("observedOn")), None)
        harvest = crop["stages"][-1]

        def window(start, end, sown=sown):
            return f"{_day(sown + timedelta(days=start), lang)} – {_day(sown + timedelta(days=end), lang)}"

        name = crop[lang] + (f" ({_clean(it['variety'])})" if it.get("variety") else "")
        acres, age = f"{float(it['area_acres']):g}", (today - sown).days
        line = (f"- {name}: {acres} एकड़, बुवाई {_day(sown, lang)}, आज {age}वाँ दिन" if hi
                else f"- {name}: {acres} acre, sown {_day(sown, lang)}, day {age}")
        if nxt:
            line += f"; {'अगली अवस्था' if hi else 'next stage'}: {nxt['name'][lang]}, {window(nxt['start'], nxt['end'])}"
        line += f"; {'कटाई' if hi else 'harvest usually'} {window(harvest.start, harvest.end)}"
        late = [r["name"][lang] for r in a["stages"] if r["status"] in ("overdue", "needs_photo_check")]
        if late:
            line += f"; {'ध्यान दें' if hi else 'needs attention'}: {', '.join(late)}"
        lines.append(line)
    return lines


def _inventory(user_id: str, lang: str) -> list[str]:
    items = _query("inventory", user_id)
    if not items:
        return []
    totals = defaultdict(lambda: defaultdict(float))
    value = 0.0
    for it in items:
        q, p = float(it["quantity"]), float(it["price"])
        totals[it.get("category", "produce")][it.get("unit", "kg")] += q
        value += q * p
    lines = [f"- कुल {len(items)} चीज़ें, कीमत लगभग ₹{value:,.0f}" if lang == "hi"
             else f"- {len(items)} items, total value about Rs {value:,.0f}"]
    for cat, units in sorted(totals.items()):
        lines.append(f"- {_word(cat, lang)}: " + ", ".join(f"{q:g} {_word(u, lang)}" for u, q in units.items()))
    for it in sorted(items, key=lambda i: i["updated_at"], reverse=True)[:MAX_ITEMS]:
        unit = _word(it.get("unit", "kg"), lang)
        lines.append(f"- {_clean(it['product_name'])} ({_clean(it['variety'])}): {float(it['quantity']):g} {unit}, "
                     f"₹{float(it['price']):g}/{unit}")
    return lines


def _reports(user_id: str, lang: str) -> list[str]:
    items = sorted(_query("reports", user_id), key=lambda r: r.get("created_at", ""), reverse=True)
    lines = []
    for r in items[:MAX_REPORTS]:
        note = f"; {'अधिकारी' if lang == 'hi' else 'officer'}: {_clean(r['admin_note'], 120)}" if r.get("admin_note") else ""
        lines.append(f"- {_clean(r['crop'])}, {_word(r['category'], lang)}, {_word(r['severity'], lang)}: "
                     f"{_word(r['status'], lang)} ({str(r.get('created_at', ''))[:10]}){note}")
    return lines


def summary(user_id: str, language: str = "en", today: date | None = None) -> str:
    """The farmer's records, ready to show them, or "" when there is nothing (or it cannot be read)."""
    today = today or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()  # India time
    hi = language == "hi"
    try:
        parts = []
        for title, rows in (("खेत में फसलें" if hi else "Your crops", _crops(user_id, today, language)),
                            ("आपका भंडार" if hi else "Your stock", _inventory(user_id, language)),
                            ("आपकी शिकायतें" if hi else "Your problem reports", _reports(user_id, language))):
            if rows:
                parts += [f"**{title}**", *rows]
        return "\n".join(parts)[:2500]
    except Exception:  # noqa: BLE001 - the farm summary is a bonus; never fail the question over it
        log.warning("could not build the farm summary", exc_info=True)
        return ""


_LOOKUP = re.compile(r"\b(how much|how many|what|which|show|list|status|total)\b|कितन|दिखा|बता|क्या है|स्थिति", re.I)
_RECORD = re.compile(r"\b(stock|inventory|reports?|complaints?)\b|भंडार|स्टॉक|शिकायत|रिपोर्ट", re.I)
_NEEDS_AI = re.compile(r"\b(add|save|record|put|how (do|to|can|should)|should|control|treat|protect|sell|price)\b"
                       r"|जोड़|दर्ज|लिख|डाल|कैसे|चाहिए|बेच|बचा|दवा", re.I)


def is_lookup(question: str) -> bool:
    """A plain "how much is in my stock?" question: the records are the whole answer, no AI needed."""
    return bool(_LOOKUP.search(question) and _RECORD.search(question) and not _NEEDS_AI.search(question))


def is_personal(question: str) -> bool:
    return bool(PERSONAL.search(question))
