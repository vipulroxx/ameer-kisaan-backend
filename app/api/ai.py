import time
import uuid

from boto3.dynamodb.conditions import Key
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile

from app.ai import agent, guardrails, vision
from app.ai.providers import DailyBudgetExhausted, ProviderRateLimited, ProviderUnavailable
from app.api.reports import read_limited
from app.core import audit
from app.core.deps import CurrentUser, get_current_user, rate_limit
from app.db import storage
from app.db.dynamo import table
from app.schemas import AskRequest, AskResponse, Prediction, VisionResponse
from app.services import users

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


def _save_history(user_id: str, question: str, result: dict) -> None:
    now = time.time()
    redacted_q, _ = guardrails.redact_pii(question)
    table("chat").put_item(Item={
        "user_id": user_id, "message_id": f"{int(now * 1000):015d}#{uuid.uuid4().hex[:8]}",
        "question": redacted_q, "answer": result["answer"], "grounded": result["grounded"],
        "sources": [{"title": s["title"], "url": s.get("url"), "kind": s.get("kind", "guide")} for s in result["sources"]],
        "steps": result.get("steps", []), "expires_at": int(now) + HISTORY_DAYS * 86400,
    })


def _recent_turns(user_id: str) -> list[tuple[str, str]]:
    """The last few questions and answers of this conversation, oldest first.
    "New chat" deletes them, which starts a fresh context."""
    try:
        resp = table("chat").query(KeyConditionExpression=Key("user_id").eq(user_id), ScanIndexForward=False,
                                   Limit=agent.HISTORY_TURNS)
    except Exception:  # history is a nice-to-have; never fail the question over it
        return []
    now = time.time()
    items = [i for i in resp.get("Items", []) if int(i.get("expires_at", now + 1)) > now]
    return [(i["question"], i["answer"]) for i in reversed(items)]


@router.post("/assistant/ask", response_model=AskResponse,
             dependencies=[Depends(rate_limit("assistant", 20, 60))])
def ask(body: AskRequest, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    profile = users.get_user(user.id) or {}
    farmer = {"crops": profile.get("preferred_crops", []), "district": body.district}
    lang = agent.detect_language(body.question, body.language if body.language in ("en", "hi") else "en")
    try:
        result = agent.answer(body.question, body.language, farmer, _recent_turns(user.id))
    except guardrails.GuardrailViolation as exc:
        bg.add_task(audit.record, "assistant.blocked", user.id, outcome="blocked")
        raise HTTPException(400, str(exc))
    except DailyBudgetExhausted:
        # Zero-cost limit (see Settings.ai_daily_*): resets at 00:00 UTC, 5:30 AM in India.
        raise HTTPException(503, ERRORS["budget"][lang], headers={"Retry-After": "3600"})
    except ProviderRateLimited:
        raise HTTPException(503, ERRORS["busy"][lang], headers={"Retry-After": "60"})
    except ProviderUnavailable:
        raise HTTPException(503, ERRORS["down"][lang])
    bg.add_task(_save_history, user.id, body.question, result)
    return result


@router.get("/assistant/history")
def history(limit: int = 20, user: CurrentUser = Depends(get_current_user)):
    resp = table("chat").query(KeyConditionExpression=Key("user_id").eq(user.id), ScanIndexForward=False,
                               Limit=min(max(limit, 1), 50))
    def source(x):  # older history rows stored titles only
        return x if isinstance(x, dict) else {"title": x, "url": None, "kind": "guide"}
    return {"items": [{"question": i["question"], "answer": i["answer"], "grounded": i["grounded"],
                       "sources": [source(x) for x in i.get("sources", [])], "steps": i.get("steps", [])}
                      for i in resp.get("Items", [])]}


@router.delete("/assistant/history", status_code=204)
def clear_history(user: CurrentUser = Depends(get_current_user)):
    """Start a new conversation: deletes this farmer's saved questions and answers."""
    t = table("chat")
    kwargs = {"KeyConditionExpression": Key("user_id").eq(user.id)}
    while True:
        resp = t.query(**kwargs)
        for i in resp.get("Items", []):
            t.delete_item(Key={"user_id": user.id, "message_id": i["message_id"]})
        if "LastEvaluatedKey" not in resp:
            break
        kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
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
