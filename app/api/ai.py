import contextlib
import logging
import re
import time
import uuid

from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile

from app.ai import agent, farm_context, guardrails, translate, vision
from app.ai.languages import CODES, say
from app.ai.providers import DailyBudgetExhausted, ProviderRateLimited, ProviderUnavailable
from app.api.reports import read_limited
from app.core import audit
from app.core.deps import CurrentUser, get_current_user, rate_limit
from app.db import storage
from app.db.dynamo import table
from app.schemas import CONVERSATION_ID_PATTERN, AskRequest, AskResponse, Prediction, TranslateRequest, VisionResponse

log = logging.getLogger("assistant")
router = APIRouter(tags=["ai"])
ERRORS = {
    "budget": {"en": "Kisaan AI has answered all the questions it can for free today. It will be back tomorrow after 5:30 AM.",
               "hi": "किसान AI आज के सभी निःशुल्क सवालों के जवाब दे चुका है। कल सुबह 5:30 बजे के बाद फिर पूछें।"},
    "busy": {"en": "Kisaan AI is busy right now. Please ask again in a minute.",
             "hi": "किसान AI अभी व्यस्त है। कृपया एक मिनट बाद फिर पूछें।"},
    "down": {"en": "The assistant is temporarily unavailable. Please try again shortly.",
             "hi": "किसान AI अभी उपलब्ध नहीं है। थोड़ी देर बाद फिर कोशिश करें।"},
}
HISTORY_DAYS = 90
RECORDS_SHOWN = "(The app showed the farmer their own records.)"


LEGACY_CONVERSATION = "earlier"  # chats saved before conversations existed
CONVERSATION_ID = re.compile(CONVERSATION_ID_PATTERN)


def _conversation(item: dict) -> str:
    return item.get("conversation_id") or LEGACY_CONVERSATION


def _user_items(user_id: str, include_expired: bool = False) -> list[dict]:
    """All of this farmer's saved, unexpired questions and answers, newest first."""
    t, now, items = table("chat"), time.time(), []
    kwargs = {"KeyConditionExpression": Key("user_id").eq(user_id), "ScanIndexForward": False}
    while True:
        resp = t.query(**kwargs)
        items += [i for i in resp.get("Items", []) if include_expired or int(i.get("expires_at", now + 1)) > now]
        if "LastEvaluatedKey" not in resp:
            return items
        kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]


def _valid_conversation(conversation_id: str | None) -> str | None:
    if conversation_id is not None and not CONVERSATION_ID.match(conversation_id):
        raise HTTPException(422, "Invalid conversation id")
    return conversation_id


def _new_message_id() -> str:
    return f"{int(time.time() * 1000):015d}#{uuid.uuid4().hex[:8]}"


def _has_farm(sources: list) -> bool:
    return any(isinstance(x, dict) and x.get("kind") == "farm" for x in sources)


def _save_history(user_id: str, message_id: str, conversation_id: str, question: str, result: dict) -> None:
    now = time.time()
    redacted_q, _ = guardrails.redact_pii(question)
    # The records shown today, in every language: a later switch needs them as they were, and no AI may see them.
    farm = {f"farm_{x}": farm_context.summary(user_id, x) for x in CODES} if _has_farm(result["sources"]) else {}
    table("chat").put_item(Item={
        **farm,
        "user_id": user_id, "message_id": message_id,
        "conversation_id": conversation_id,
        "question": redacted_q, "answer": result["answer"], "grounded": result["grounded"],
        "sources": [{"title": s["title"], "url": s.get("url"), "kind": s.get("kind", "guide")} for s in result["sources"]],
        "steps": result.get("steps", []), "follow_ups": result.get("follow_ups", []),
        "expires_at": int(now) + HISTORY_DAYS * 86400,
    })


def _recent_turns(user_id: str, conversation_id: str) -> list[tuple[str, str]]:
    """The last few questions and answers of this conversation, oldest first."""
    try:
        items = [i for i in _user_items(user_id) if _conversation(i) == conversation_id]
    except Exception:  # history is a nice-to-have; never fail the question over it
        log.warning("could not load conversation context", exc_info=True)
        return []
    # Earlier turns go to the AI provider, so an answer that shows the farmer's records is left out.
    return [(i["question"], RECORDS_SHOWN if _has_farm(i.get("sources", []))
             else i["answer"]) for i in reversed(items[:agent.HISTORY_TURNS])]


@router.post("/assistant/ask", response_model=AskResponse,
             dependencies=[Depends(rate_limit("assistant", 20, 60))])
def ask(body: AskRequest, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    farmer = {"district": body.district}
    lang = agent.detect_language(body.question, body.language)
    conversation_id = body.conversation_id or uuid.uuid4().hex
    turns = _recent_turns(user.id, conversation_id) if body.conversation_id else []
    try:
        result = agent.answer(body.question, body.language, farmer, turns, farm_context.summary(user.id, lang))
    except guardrails.GuardrailViolation as exc:
        bg.add_task(audit.record, "assistant.blocked", user.id, outcome="blocked")
        raise HTTPException(400, str(exc))
    except DailyBudgetExhausted:
        # Zero-cost limit (see Settings.ai_daily_*): resets at 00:00 UTC, 5:30 AM in India.
        raise HTTPException(503, say(ERRORS["budget"], lang), headers={"Retry-After": "3600"})
    except ProviderRateLimited:
        raise HTTPException(503, say(ERRORS["busy"], lang), headers={"Retry-After": "60"})
    except ProviderUnavailable:
        raise HTTPException(503, say(ERRORS["down"], lang))
    message_id = _new_message_id()
    bg.add_task(_save_history, user.id, message_id, conversation_id, body.question, result)
    return {**result, "conversation_id": conversation_id, "message_id": message_id}


def _translations(item: dict) -> dict:
    """Finished translations of one saved message: {"hi": {question, answer, followUps}}."""
    return {x: item[f"tr_{x}"] for x in CODES if item.get(f"tr_{x}")}


@router.post("/assistant/translate", dependencies=[Depends(rate_limit("translate", 40, 60))])
def translate_message(body: TranslateRequest, user: CurrentUser = Depends(get_current_user)):
    """One saved question and answer in another language. Kept with the chat, so each is translated once."""
    key, lang = {"user_id": user.id, "message_id": body.message_id}, body.language
    item = table("chat").get_item(Key=key).get("Item")
    if not item or int(item.get("expires_at", time.time() + 1)) <= time.time():
        raise HTTPException(404, "Message not found")
    if item.get(f"tr_{lang}"):
        return item[f"tr_{lang}"]
    records, mark, rest = translate.split_farm(item["answer"], item.get("sources", []))
    follow_ups = list(item.get("follow_ups", []))
    try:
        q, a, *f = translate.translate([item["question"], rest, *follow_ups], lang)
    except translate.TranslationRejected:
        raise HTTPException(422, say({"en": "This could not be translated safely, so the original is shown.",
                                  "hi": "इसका अनुवाद भरोसेमंद नहीं था, इसलिए मूल जवाब दिखाया गया है।"}, lang))
    except DailyBudgetExhausted:
        raise HTTPException(503, say(ERRORS["budget"], lang), headers={"Retry-After": "3600"})
    except ProviderRateLimited:
        raise HTTPException(503, say(ERRORS["busy"], lang), headers={"Retry-After": "60"})
    except ProviderUnavailable:
        raise HTTPException(503, say(ERRORS["down"], lang))
    if records:
        # Chats saved before every language was kept show their records as they were written.
        a = (item.get(f"farm_{lang}") or records) + mark + (f"\n\n{a}" if a else "")
    done = {"question": q, "answer": a, "followUps": f}
    with contextlib.suppress(ClientError):  # the chat was deleted meanwhile: do not bring it back
        table("chat").update_item(Key=key, UpdateExpression=f"SET tr_{lang} = :v", ExpressionAttributeValues={":v": done},
                                  ConditionExpression="attribute_exists(message_id)")
    return done


@router.get("/assistant/conversations")
def conversations(user: CurrentUser = Depends(get_current_user)):
    """Past chats, newest first: id, title (the first question), last activity and size."""
    groups: dict[str, list[dict]] = {}
    for i in _user_items(user.id):  # newest first, so each group's first item is its latest
        groups.setdefault(_conversation(i), []).append(i)
    out = [{"id": cid, "title": items[-1]["question"][:80], "count": len(items),
            "titles": {x: v["question"][:80] for x, v in _translations(items[-1]).items()},
            "updatedAt": int(items[0]["message_id"].split("#")[0]) // 1000}
           for cid, items in groups.items()]
    return {"items": out[:50]}


@router.get("/assistant/history")
def history(limit: int = 20, conversation_id: str | None = None, user: CurrentUser = Depends(get_current_user)):
    """Messages of one conversation, newest first. Without an id: the latest conversation."""
    _valid_conversation(conversation_id)
    items = _user_items(user.id)
    if conversation_id is None and items:
        conversation_id = _conversation(items[0])
    items = [i for i in items if _conversation(i) == conversation_id][:min(max(limit, 1), 50)]

    def source(x):  # older history rows stored titles only
        return {**x, "url": guardrails.safe_url(x.get("url"))} if isinstance(x, dict) else {"title": x, "url": None, "kind": "guide"}
    return {"conversationId": conversation_id,
            "items": [{"id": i["message_id"], "translations": _translations(i),
                       "question": i["question"], "answer": i["answer"], "grounded": i["grounded"],
                       "sources": [source(x) for x in i.get("sources", [])], "steps": i.get("steps", []),
                       "followUps": i.get("follow_ups", [])}
                      for i in items]}


@router.delete("/assistant/history", status_code=204)
def clear_history(conversation_id: str | None = None, user: CurrentUser = Depends(get_current_user)):
    """Delete one conversation, or with no id every saved question and answer."""
    _valid_conversation(conversation_id)
    t = table("chat")
    for i in _user_items(user.id, include_expired=True):
        if conversation_id is None or _conversation(i) == conversation_id:
            t.delete_item(Key={"user_id": user.id, "message_id": i["message_id"]})
    return Response(status_code=204)


@router.post("/vision/identify-crop", response_model=VisionResponse,
             dependencies=[Depends(rate_limit("vision", 20, 60))])
async def identify_crop(photo: UploadFile = File(...), user: CurrentUser = Depends(get_current_user)):
    try:
        clean, _ = storage.sanitize_image(await read_limited(photo))
    except storage.InvalidImage as exc:
        raise HTTPException(415, str(exc))
    try:
        clf = vision.get_classifier()
    except vision.ModelNotReady as exc:
        raise HTTPException(503, str(exc))
    preds = clf.predict(clean)
    return VisionResponse(predictions=[Prediction(label=label, probability=round(p, 4)) for label, p in preds],
                          model_version=clf.version)
