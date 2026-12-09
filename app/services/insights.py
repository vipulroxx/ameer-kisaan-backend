"""The admin's daily report: everything happening in Ameer Kisaan, in aggregate.

Privacy: the report never contains a name, email, phone number, Farmer ID or user id. Users are
counted, not listed; Kisaan AI questions are already PII-redacted when saved and only appear as
topics, plus a few shortened examples of questions the guides could not answer (to find gaps).
"""
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

from boto3.dynamodb.conditions import Attr, Key

from app.ai import guardrails
from app.ai.providers import usage_today
from app.core.config import get_settings
from app.db.dynamo import table
from app.services import crop_calendar as cal
from app.services import economics

IST = timezone(timedelta(hours=5, minutes=30))
TREND_DAYS = 14

TOPICS = {
    "pest": r"pest|insect|borer|aphid|hopper|worm|caterpillar|कीट|इल्ली|माहू|सूंडी|फुदका|कीड़",
    "disease": r"disease|blight|rot|fung|wilt|virus|spot|रोग|झुलसा|सड़|फफूंद|बीमारी|धब्बे",
    "weather": r"weather|rain|forecast|temperature|frost|storm|मौसम|बारिश|पाला|ठंड|तूफ़ान|आंधी",
    "sowing": r"\bsow|seed|variet|nursery|transplant|बुवाई|बोएँ|बोना|बीज|किस्म|रोपाई|नर्सरी",
    "fertiliser": r"fertili|urea|\bdap\b|manure|compost|npk|potash|खाद|यूरिया|डीएपी|गोबर|पोटाश",
    "irrigation": r"irrigat|water|pump|सिंचाई|पानी|पंप",
    "harvest": r"harvest|yield|storage|कटाई|उपज|पैदावार|भंडारण",
    "market": r"price|mandi|sell|\bmsp\b|\brate\b|market|भाव|मंडी|बेच|दाम|बाज़ार",
    "schemes": r"scheme|yojana|kisan|\bkcc\b|loan|subsid|insurance|farmer id|योजना|ऋण|कर्ज|बीमा|अनुदान|किस्त",
    "my_farm": r"\bmy (stock|crop|field|report)|मेरा|मेरी|मेरे",
}
TOPIC_RE = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
CROP_WORDS = {
    "rice": r"rice|paddy|dhan|धान|चावल", "maize": r"maize|corn|makka|मक्का", "madua": r"madua|ragi|finger millet|मडुआ|रागी",
    "arhar": r"arhar|\btur\b|pigeon ?pea|अरहर", "urad": r"urad|black gram|उड़द|उरद", "groundnut": r"groundnut|peanut|मूंगफली",
    "wheat": r"wheat|gehu|गेहूं|गेहूँ", "chana": r"chana|chickpea|\bgram\b|चना", "mustard": r"mustard|sarso|सरसों",
    "potato": r"potato|aloo|आलू", "tomato": r"tomato|tamatar|टमाटर",
}
CROP_RE = {k: re.compile(v, re.I) for k, v in CROP_WORDS.items()}
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


# --- data access ---------------------------------------------------------------

def _scan(name: str, **kw) -> list[dict]:
    items, start = [], None
    while True:
        if start:
            kw["ExclusiveStartKey"] = start
        resp = table(name).scan(**kw)
        items += resp.get("Items", [])
        start = resp.get("LastEvaluatedKey")
        if not start:
            return items


def _audit_day(utc_day: str) -> list[dict]:
    items, start = [], None
    while True:
        kw = {"KeyConditionExpression": Key("day").eq(utc_day)}
        if start:
            kw["ExclusiveStartKey"] = start
        resp = table("audit").query(**kw)
        items += resp.get("Items", [])
        start = resp.get("LastEvaluatedKey")
        if not start:
            return items


def _ist_day(iso: str | None) -> date | None:
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).date()


def _chat_day(item: dict) -> date | None:
    try:
        ms = int(str(item["message_id"]).split("#")[0])
    except (KeyError, ValueError):
        return None
    return datetime.fromtimestamp(ms / 1000, IST).date()


def today_ist() -> date:
    return datetime.now(IST).date()


def _short(text: str, n: int = 140) -> str:
    text = guardrails.redact_pii(re.sub(r"\s+", " ", str(text)))[0].strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def _top(counter: Counter, n: int = 10) -> list[dict]:
    return [{"key": k, "count": v} for k, v in counter.most_common(n)]


def _pct(a: float, b: float) -> float | None:
    return round(100 * a / b, 1) if b else None


# --- sections --------------------------------------------------------------------

def _users(users: list[dict], day: date) -> dict:
    created = [_ist_day(u.get("created_at")) for u in users]
    farmers = [u for u in users if u.get("role", "user") != "admin"]
    crops = Counter(c for u in farmers for c in (u.get("preferred_crops") or []))
    complete = sum(1 for u in farmers if u.get("farm_id") and u.get("preferred_crops"))
    return {
        "total": len(users), "farmers": len(farmers), "admins": len(users) - len(farmers),
        "disabled": sum(1 for u in users if u.get("disabled")),
        "newToday": sum(1 for d in created if d == day),
        "new7d": sum(1 for d in created if d and day - timedelta(days=6) <= d <= day),
        "new30d": sum(1 for d in created if d and day - timedelta(days=29) <= d <= day),
        "byType": _top(Counter(u.get("user_type", "Farmer") for u in users)),
        "withPhonePct": _pct(sum(1 for u in farmers if u.get("phone_number")), len(farmers)),
        "withFarmerIdPct": _pct(sum(1 for u in farmers if u.get("farm_id")), len(farmers)),
        "profileCompletePct": _pct(complete, len(farmers)),
        "preferredCrops": _top(crops),
    }


def _activity(day: date, audit_by_day: dict[date, list[dict]], total_users: int) -> dict:
    def actors(days):
        return {e["actor_id"] for d in days for e in audit_by_day.get(d, []) if e.get("actor_id") not in (None, "anonymous")}

    today = audit_by_day.get(day, [])
    dau = actors([day])
    wau = actors([day - timedelta(days=i) for i in range(7)])
    mau = actors([day - timedelta(days=i) for i in range(30)])
    actions = Counter(e.get("action") for e in today if e.get("outcome", "success") == "success")
    failed_logins = sum(1 for e in today if e.get("action") == "auth.login" and e.get("outcome") != "success")
    return {
        "dailyActive": len(dau), "weeklyActive": len(wau), "monthlyActive": len(mau),
        "stickinessPct": _pct(len(dau), len(mau)), "activeOfAllPct": _pct(len(mau), total_users),
        "logins": actions.get("auth.login", 0), "failedLogins": failed_logins,
        "lockedAccounts": sum(1 for e in today if e.get("outcome") == "locked"),
        "registrations": actions.get("user.register", 0), "deletedAccounts": actions.get("user.delete_account", 0),
        "aiBlocked": sum(1 for e in today if e.get("action") == "assistant.blocked"),
        "events": _top(actions, 20),
    }


def _ai(chats: list[dict], day: date) -> dict:
    today = [c for c in chats if _chat_day(c) == day]
    week = [c for c in chats if (d := _chat_day(c)) and day - timedelta(days=6) <= d <= day]
    topics, crops, tools, sources = Counter(), Counter(), Counter(), Counter()
    for c in week:
        q = c.get("question", "")
        topics.update(k for k, r in TOPIC_RE.items() if r.search(q))
        if not any(r.search(q) for r in TOPIC_RE.values()):
            topics["other"] += 1
        crops.update(k for k, r in CROP_RE.items() if r.search(q))
        tools.update(s.get("tool") for s in c.get("steps") or [] if isinstance(s, dict))
        sources.update(s.get("kind", "guide") for s in c.get("sources") or [] if isinstance(s, dict))
    hindi = sum(1 for c in today if DEVANAGARI.search(c.get("question", "")))
    ungrounded = [c for c in week if not c.get("grounded")]
    return {
        "questionsToday": len(today), "questions7d": len(week),
        "askersToday": len({c["user_id"] for c in today}), "askers7d": len({c["user_id"] for c in week}),
        "conversationsToday": len({c.get("conversation_id") for c in today}),
        "perAskerToday": round(len(today) / max(len({c["user_id"] for c in today}), 1), 1),
        "hindiPct": _pct(hindi, len(today)),
        "groundedPct7d": _pct(len(week) - len(ungrounded), len(week)),
        "topics7d": _top(topics), "cropsAsked7d": _top(crops), "tools7d": _top(tools), "sources7d": _top(sources),
        # Questions the app's guides could not answer: what to add to the knowledge base next.
        "gaps7d": list(dict.fromkeys(_short(c.get("question", ""))
                                     for c in sorted(ungrounded, key=lambda c: c["message_id"], reverse=True)))[:8],
    }


def _crops(cycles: list[dict], day: date) -> dict:
    by_crop = defaultdict(lambda: {"cycles": 0, "acres": 0.0, "farmers": set()})
    by_district = defaultdict(lambda: {"cycles": 0, "acres": 0.0})
    season, status = Counter(), Counter()
    harvest_soon, attention, started = [], 0, Counter()
    economics_rows = defaultdict(lambda: {"acres": 0.0})
    for c in cycles:
        try:
            crop = cal.get_crop(c["crop"])
            sown = date.fromisoformat(c["sown_on"])
        except (cal.CalendarError, KeyError, ValueError, TypeError):  # noqa: S112 - one odd record must not break the report
            continue
        acres = float(c.get("area_acres") or 0)
        last = crop["stages"][-1]
        day_now = (day - sown).days
        if day_now > last.end + 30:
            status["finished"] += 1
            continue
        a = cal.analyse(c["crop"], sown, c.get("stages") or [], day)
        status["active"] += 1
        if a["issues"]:
            attention += 1
        row = by_crop[c["crop"]]
        row["cycles"] += 1
        row["acres"] += acres
        row["farmers"].add(c["owner_id"])
        dist = c.get("district") or "Not given"
        by_district[dist]["cycles"] += 1
        by_district[dist]["acres"] += acres
        season[crop["season"]] += 1
        economics_rows[c["crop"]]["acres"] += acres
        h_start, h_end = sown + timedelta(days=last.start), sown + timedelta(days=last.end)
        if h_end >= day and h_start <= day + timedelta(days=30):
            harvest_soon.append((c["crop"], acres, h_start))
        sd = _ist_day(c.get("created_at"))
        if sd and day - timedelta(days=6) <= sd <= day:
            started[c["crop"]] += 1

    soon = defaultdict(lambda: {"cycles": 0, "acres": 0.0, "from": None})
    for crop, acres, start in harvest_soon:
        r = soon[crop]
        r["cycles"] += 1
        r["acres"] += acres
        r["from"] = min(filter(None, [r["from"], start]))
    value_rows, totals = [], {"quintals": 0.0, "grossRs": 0, "costRs": 0, "netRs": 0}
    for crop, r in sorted(economics_rows.items(), key=lambda kv: -kv[1]["acres"]):
        est = economics.estimate(crop, r["acres"])
        if est:
            value_rows.append({"crop": crop, "acres": round(r["acres"], 2), **est})
            for k in totals:
                totals[k] += est[k]
    return {
        "active": status["active"], "finished": status["finished"],
        "acres": round(sum(r["acres"] for r in by_crop.values()), 2),
        "farmersTracking": len({f for r in by_crop.values() for f in r["farmers"]}),
        "needAttention": attention, "startedLast7d": sum(started.values()),
        "byCrop": sorted([{"crop": k, "cycles": v["cycles"], "acres": round(v["acres"], 2), "farmers": len(v["farmers"])}
                          for k, v in by_crop.items()], key=lambda r: -r["acres"]),
        "bySeason": _top(season), "byDistrict": sorted([{"district": k, "cycles": v["cycles"], "acres": round(v["acres"], 2)}
                                                       for k, v in by_district.items()], key=lambda r: -r["acres"])[:24],
        "harvestNext30d": sorted([{"crop": k, "cycles": v["cycles"], "acres": round(v["acres"], 2), "from": v["from"].isoformat()}
                                  for k, v in soon.items()], key=lambda r: r["from"]),
        "expectedValue": {"rows": value_rows, "totals": {k: round(v, 1) if k == "quintals" else round(v) for k, v in totals.items()},
                          "note": economics.NOTE},
    }


def _inventory(items: list[dict]) -> dict:
    by_cat = defaultdict(lambda: {"items": 0, "valueRs": 0.0})
    produce = defaultdict(float)
    for i in items:
        qty, price = float(i.get("quantity") or 0), float(i.get("price") or 0)
        cat = i.get("category", "produce")
        by_cat[cat]["items"] += 1
        by_cat[cat]["valueRs"] += qty * price
        if cat == "produce":
            produce[(str(i.get("product_name", "")).strip().title()[:40], i.get("unit", "kg"))] += qty
    return {
        "items": len(items), "farmers": len({i["owner_id"] for i in items}),
        "valueRs": round(sum(v["valueRs"] for v in by_cat.values())),
        "byCategory": sorted([{"category": k, "items": v["items"], "valueRs": round(v["valueRs"])} for k, v in by_cat.items()],
                             key=lambda r: -r["valueRs"]),
        "produce": [{"product": p, "unit": u, "quantity": round(q, 2)}
                    for (p, u), q in sorted(produce.items(), key=lambda kv: -kv[1])[:15]],
    }


def _reports(reports: list[dict], day: date) -> dict:
    status = Counter(r.get("status", "open") for r in reports)
    open_ = [r for r in reports if r.get("status", "open") in ("open", "in_review", "in_progress")]
    ages = [(day - d).days for r in open_ if (d := _ist_day(r.get("created_at")))]
    resolved = [r for r in reports if r.get("status") == "resolved"]
    hours = []
    for r in resolved:
        try:
            a = datetime.fromisoformat(r["created_at"])
            b = datetime.fromisoformat(r.get("updated_at") or r["created_at"])
            hours.append((b - a).total_seconds() / 3600)
        except (KeyError, ValueError):
            pass
    return {
        "total": len(reports), "newToday": sum(1 for r in reports if _ist_day(r.get("created_at")) == day),
        "byStatus": _top(status), "open": len(open_),
        "openOver7d": sum(1 for a in ages if a > 7), "oldestOpenDays": max(ages) if ages else None,
        "urgentOpen": sum(1 for r in open_ if r.get("severity") in ("high", "critical")),
        "avgResolveHours": round(sum(hours) / len(hours), 1) if hours else None,
        "byCategory": _top(Counter(r.get("category") for r in reports)),
        "bySeverity": _top(Counter(r.get("severity") for r in reports)),
        "byDistrict": _top(Counter(r.get("district") or "Not given" for r in reports)),
        "byCrop": _top(Counter(str(r.get("crop", "")).strip().title() for r in reports)),
    }


def _forum(items: list[dict], day: date) -> dict:
    posts = [i for i in items if i.get("sk") == "META"]
    replies = [i for i in items if str(i.get("sk", "")).startswith("REPLY#")]
    week = [p for p in posts if (d := _ist_day(p.get("created_at"))) and day - timedelta(days=6) <= d <= day]
    return {
        "posts": len(posts), "replies": len(replies), "likes": sum(int(p.get("likes", 0)) for p in posts),
        "postsToday": sum(1 for p in posts if _ist_day(p.get("created_at")) == day),
        "repliesToday": sum(1 for r in replies if _ist_day(r.get("created_at")) == day),
        "posters7d": len({p.get("author_id") for p in week}),
        "unanswered7d": sum(1 for p in week if not any(r["pk"] == p["pk"] for r in replies)),
        "topPosts7d": [{"text": _short(p.get("text", ""), 120), "likes": int(p.get("likes", 0))}
                       for p in sorted(week, key=lambda p: -int(p.get("likes", 0)))[:5]],
    }


def _platform() -> dict:
    s = get_settings()
    chat, embed = usage_today("chat"), usage_today("embed")
    return {
        "runningCostRs": 0, "revenueRs": 0,
        "aiRequestsToday": chat["requests"], "aiRequestsCap": s.ai_daily_chat_requests,
        "aiRequestsUsedPct": _pct(chat["requests"], s.ai_daily_chat_requests),
        "aiTokensToday": chat["tokens"], "aiTokensCap": s.ai_daily_chat_tokens,
        "aiTokensUsedPct": _pct(chat["tokens"], s.ai_daily_chat_tokens),
        "embeddingsToday": embed["requests"], "embeddingsCap": s.ai_daily_embed_requests,
        "note": "Free plans only (Render, Supabase, Groq, Google AI). The caps above stop usage before any charge is possible.",
    }


def _trend(day: date, users, chats, reports, cycles, audit_by_day) -> list[dict]:
    out = []
    for i in range(TREND_DAYS - 1, -1, -1):
        d = day - timedelta(days=i)
        out.append({
            "day": d.isoformat(),
            "signups": sum(1 for u in users if _ist_day(u.get("created_at")) == d),
            "active": len({e["actor_id"] for e in audit_by_day.get(d, []) if e.get("actor_id") not in (None, "anonymous")}),
            "questions": sum(1 for c in chats if _chat_day(c) == d),
            "reports": sum(1 for r in reports if _ist_day(r.get("created_at")) == d),
            "cropsStarted": sum(1 for c in cycles if _ist_day(c.get("created_at")) == d),
        })
    return out


def _alerts(r: dict) -> list[dict]:
    a = []
    def add(level, en, hi):
        a.append({"level": level, "en": en, "hi": hi})
    rep, plat, ai, act, crops = r["reports"], r["platform"], r["ai"], r["activity"], r["crops"]
    if rep["urgentOpen"]:
        add("high", f"{rep['urgentOpen']} serious problem report(s) are still open.", f"{rep['urgentOpen']} गंभीर शिकायतें अभी खुली हैं।")
    if rep["openOver7d"]:
        add("high", f"{rep['openOver7d']} report(s) have waited more than 7 days for an officer.",
            f"{rep['openOver7d']} शिकायतें 7 दिन से ज़्यादा से अधिकारी का इंतज़ार कर रही हैं।")
    if (plat["aiRequestsUsedPct"] or 0) >= 70 or (plat["aiTokensUsedPct"] or 0) >= 70:
        add("high", "Kisaan AI used over 70% of today's free allowance.", "किसान AI ने आज की मुफ़्त सीमा का 70% से ज़्यादा इस्तेमाल कर लिया।")
    if act["failedLogins"] >= 20 or act["lockedAccounts"]:
        add("medium", f"{act['failedLogins']} failed logins and {act['lockedAccounts']} lockouts today: check for misuse.",
            f"आज {act['failedLogins']} गलत लॉगिन और {act['lockedAccounts']} लॉक: दुरुपयोग की जाँच करें।")
    if ai["groundedPct7d"] is not None and ai["questions7d"] >= 10 and ai["groundedPct7d"] < 60:
        add("medium", f"Only {ai['groundedPct7d']}% of AI answers this week came from the app's guides: see the gaps list.",
            f"इस हफ़्ते सिर्फ़ {ai['groundedPct7d']}% जवाब ऐप की गाइड से आए: कमियों की सूची देखें।")
    if crops["needAttention"]:
        add("medium", f"{crops['needAttention']} tracked crop(s) have a late or missed stage.", f"{crops['needAttention']} फसलों में कोई चरण देर से है या छूट गया।")
    for h in crops["harvestNext30d"][:3]:
        add("info", f"Harvest window for {h['crop']} ({h['acres']} acres) starts {h['from']}.",
            f"{h['crop']} ({h['acres']} एकड़) की कटाई {h['from']} से शुरू।")
    if r["forum"]["unanswered7d"]:
        add("info", f"{r['forum']['unanswered7d']} Chaupal post(s) this week have no reply yet.",
            f"इस हफ़्ते की {r['forum']['unanswered7d']} चौपाल पोस्ट पर अभी कोई जवाब नहीं।")
    return a


def build(day: date | None = None) -> dict:
    day = day or today_ist()
    users = _scan("users", FilterExpression=Attr("pk").begins_with("USER#"))
    chats = _scan("chat")
    cycles = _scan("crops")
    inventory = _scan("inventory")
    reports = _scan("reports")
    forum = _scan("forum")
    # Audit rows are keyed by UTC day; an IST day spans two of them.
    audit_by_day: dict[date, list[dict]] = defaultdict(list)
    first = day - timedelta(days=max(30, TREND_DAYS))
    for i in range((day - first).days + 2):
        for e in _audit_day((first + timedelta(days=i)).isoformat()):
            d = _ist_day(e.get("at"))
            if d and first <= d <= day:
                audit_by_day[d].append(e)

    report = {
        "day": day.isoformat(), "generatedAt": datetime.now(timezone.utc).isoformat(),
        "users": _users(users, day),
        "activity": _activity(day, audit_by_day, len(users)),
        "ai": _ai(chats, day),
        "crops": _crops(cycles, day),
        "inventory": _inventory(inventory),
        "reports": _reports(reports, day),
        "forum": _forum(forum, day),
        "platform": _platform(),
        "trend": _trend(day, users, chats, reports, cycles, audit_by_day),
    }
    report["alerts"] = _alerts(report)
    report["headline"] = headline(report)
    return report


def headline(r: dict) -> dict:
    """The handful of numbers kept for every day (history and the morning email)."""
    return {
        "users": r["users"]["total"], "newUsers": r["users"]["newToday"],
        "dailyActive": r["activity"]["dailyActive"], "weeklyActive": r["activity"]["weeklyActive"],
        "aiQuestions": r["ai"]["questionsToday"], "aiGroundedPct": r["ai"]["groundedPct7d"],
        "activeCrops": r["crops"]["active"], "acres": r["crops"]["acres"],
        "expectedNetRs": r["crops"]["expectedValue"]["totals"]["netRs"],
        "stockValueRs": r["inventory"]["valueRs"],
        "openReports": r["reports"]["open"], "newReports": r["reports"]["newToday"],
        "forumPosts": r["forum"]["postsToday"], "aiAllowancePct": r["platform"]["aiRequestsUsedPct"],
    }


# --- daily snapshots ---------------------------------------------------------

def _dec(v):
    from decimal import Decimal
    if isinstance(v, float):
        return Decimal(str(v))
    if isinstance(v, dict):
        return {k: _dec(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_dec(x) for x in v]
    return v


def save_snapshot(report: dict) -> None:
    import json
    table("insights").put_item(Item={"pk": "DAILY", "day": report["day"], "headline": _dec(report["headline"]),
                                     "alerts": report["alerts"], "generated_at": report["generatedAt"],
                                     # The full report, so a past day still opens after chat/audit rows expire.
                                     "report_json": json.dumps(report, ensure_ascii=False)})


def saved(day: date) -> dict | None:
    import json
    item = table("insights").get_item(Key={"pk": "DAILY", "day": day.isoformat()}).get("Item")
    return json.loads(item["report_json"]) if item and item.get("report_json") else None


def ensure_daily_snapshot() -> str | None:
    """Save yesterday's (IST) report once. Runs by itself in the server (see app/main.py), so
    nothing needs setting up; the keep-awake job keeps the free server running to do it."""
    yesterday = today_ist() - timedelta(days=1)
    if table("insights").get_item(Key={"pk": "DAILY", "day": yesterday.isoformat()}).get("Item"):
        return None
    save_snapshot(build(yesterday))
    return yesterday.isoformat()


def history(days: int = 60) -> list[dict]:
    resp = table("insights").query(KeyConditionExpression=Key("pk").eq("DAILY"), ScanIndexForward=False, Limit=days)
    return [{"day": i["day"], "alertCount": len(i.get("alerts") or []),
             "highAlerts": sum(1 for a in i.get("alerts") or [] if a.get("level") == "high"),
             **{k: (float(v) if v is not None and not isinstance(v, (str, bool)) else v)
                for k, v in (i.get("headline") or {}).items()}}
            for i in reversed(resp.get("Items", []))]
