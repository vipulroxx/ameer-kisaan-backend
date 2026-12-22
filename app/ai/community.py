"""Search Kisaan Chaupal (the community forum) for what other farmers wrote.

Read-only. Posts are already PII-redacted when saved; they are redacted again here, shortened, and
never carry the author's name, so an answer cannot point at a person. Posts are other farmers'
experience, not checked advice, and the prompt tells the model to say so.
"""
import logging
import re

from boto3.dynamodb.conditions import Key

from app.ai import guardrails
from app.db.dynamo import table

log = logging.getLogger("community")
INTENT = re.compile(r"\b(other farmers?|farmers say|community|forum|chaupal|anyone|neighbou?rs?)\b|चौपाल|दूसरे किसान|"
                    r"और किसान|किसानों ने|किसी ने|गाँव के लोग|চৌপাল|অন্য কৃষক|কৃষকরা|গ্রামের লোক", re.I)
SCAN_PAGES, PAGE = 4, 50
_WORD = re.compile(r"[a-z0-9]{3,}|[ऀ-ॿ]{2,}|[ঀ-৿]{2,}")
_STOP = {"the", "and", "for", "how", "what", "with", "are", "you", "this", "that", "have", "should", "other", "farmers",
         "क्या", "कैसे", "में", "है", "हैं", "के", "की", "का", "को", "से", "पर", "और", "किसान", "दूसरे", "चौपाल",
         "কী", "কি", "কীভাবে", "আছে", "এবং", "আর", "থেকে", "জন্য", "আমার", "অন্য", "কৃষক", "কৃষকরা", "চৌপাল"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def _recent_posts() -> list[dict]:
    items, start = [], None
    for _ in range(SCAN_PAGES):
        kwargs = {"IndexName": "feed-index", "KeyConditionExpression": Key("feed").eq("ALL"),
                  "ScanIndexForward": False, "Limit": PAGE}
        if start:
            kwargs["ExclusiveStartKey"] = start
        resp = table("forum").query(**kwargs)
        items += resp.get("Items", [])
        start = resp.get("LastEvaluatedKey")
        if not start:
            break
    return items


def search(query: str, limit: int = 3) -> list[dict]:
    want = _words(query)
    if not want:
        return []
    try:
        posts = _recent_posts()
    except Exception:  # noqa: BLE001 - a forum hiccup must not break the answer
        log.warning("community search failed", exc_info=True)
        return []
    scored = []
    for p in posts:
        overlap = len(want & _words(p.get("text", "")))
        if overlap:
            scored.append((overlap + min(int(p.get("likes", 0)), 5) * 0.1, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for score, p in scored[:limit]:
        text = guardrails.redact_pii(re.sub(r"[<>]", "", p["text"]))[0][:500]
        out.append({"title": f"Kisaan Chaupal post ({str(p.get('created_at', ''))[:10]}, {int(p.get('likes', 0))} likes)",
                    "text": f"A farmer wrote: {text}", "document": f"forum:{p['post_id']}", "kind": "community",
                    "score": round(min(score / max(len(want), 1), 1.0), 3)})
    return out
