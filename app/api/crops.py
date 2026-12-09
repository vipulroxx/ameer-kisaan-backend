"""Crop cycles: a farmer's season for one crop, tracked stage by stage with photos.

Business rules (see app/services/crop_calendar.py):
  * stages are recorded in order, never dated in the future, before sowing or before the previous stage,
    and never impossibly early for the stage;
  * every stage needs a photo. Where the crop classifier knows the crop, a photo that clearly shows a
    different crop is flagged and the stage is not counted as verified until it is replaced;
  * the timeline can only be sent for officer review once every stage that has started is recorded
    with an accepted photo. Sending it files a report the agriculture officers see in their queue.
"""
import uuid
from datetime import date, datetime, timedelta, timezone

from boto3.dynamodb.conditions import Key
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import Field

from app.api.reports import read_limited
from app.core import audit
from app.core.deps import CurrentUser, get_current_user, rate_limit
from app.db import storage
from app.db.dynamo import table
from app.schemas import JHARKHAND_DISTRICTS, ApiModel
from app.services import crop_calendar as cal

router = APIRouter(prefix="/crops", tags=["crops"])
MAX_CYCLES = 50


class CycleIn(ApiModel):
    crop: str = Field(min_length=2, max_length=20)
    sown_on: date
    area_acres: float = Field(gt=0, le=200)
    district: str | None = None
    variety: str = Field(default="", max_length=60, pattern=r"^[\w .()/'-]*$")


def _today() -> date:
    # Farmers record dates in India Standard Time.
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date()


def _out(item: dict) -> dict:
    stages = item.get("stages", [])
    analysis = cal.analyse(item["crop"], date.fromisoformat(item["sown_on"]), stages, _today())
    photos = {s["stage"]: storage.presigned_get(s["photo_key"]) for s in stages if s.get("photo_key")}
    checks = {s["stage"]: {"check": s.get("photo_check", "unchecked"), "predicted": s.get("predicted")} for s in stages}
    for row in analysis["stages"]:
        if row["stage"] in photos:
            row["photoUrl"] = photos[row["stage"]]
            row.update(photoCheck=checks[row["stage"]]["check"], predicted=checks[row["stage"]]["predicted"])
    return {
        "id": item["cycle_id"], "crop": item["crop"], "variety": item.get("variety", ""),
        "sownOn": item["sown_on"], "areaAcres": float(item["area_acres"]), "district": item.get("district"),
        "createdAt": item["created_at"], "submittedReportId": item.get("report_id"),
        "submittedStages": int(item.get("submitted_stages", 0)), **analysis,
    }


def _get(user_id: str, cycle_id: str) -> dict:
    item = table("crops").get_item(Key={"owner_id": user_id, "cycle_id": cycle_id}).get("Item")
    if not item:
        raise HTTPException(404, "Crop record not found")
    return item


def _check_photo(crop_key: str, image: bytes) -> tuple[str, str | None]:
    """'ok', 'mismatch' (clearly another crop) or 'unchecked' (no model for this crop, or unsure)."""
    label = cal.get_crop(crop_key)["classifier"]
    if not label:
        return "unchecked", None
    from app.ai import vision
    try:
        preds = vision.get_classifier().predict(image, top_k=3)
    except vision.ModelNotReady:
        return "unchecked", None
    top_label, top_p = preds[0]
    if any(lbl == label and p >= 0.15 for lbl, p in preds):
        return "ok", top_label
    if top_p >= 0.5:
        return "mismatch", top_label
    return "unchecked", top_label


@router.get("/calendar")
def calendar():
    return {"crops": cal.catalogue(), "districts": JHARKHAND_DISTRICTS}


@router.get("/cycles")
def list_cycles(user: CurrentUser = Depends(get_current_user)):
    items = table("crops").query(KeyConditionExpression=Key("owner_id").eq(user.id)).get("Items", [])
    return [_out(i) for i in sorted(items, key=lambda i: i["created_at"], reverse=True)]


@router.post("/cycles", status_code=201)
def create_cycle(body: CycleIn, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    try:
        crop = cal.get_crop(body.crop)
    except cal.CalendarError:
        raise HTTPException(422, "Choose a crop from the list.")
    _check_sown_on(crop, body.sown_on)
    if body.district and body.district not in JHARKHAND_DISTRICTS:
        raise HTTPException(422, "Choose a Jharkhand district from the list.")
    count = table("crops").query(KeyConditionExpression=Key("owner_id").eq(user.id), Select="COUNT")["Count"]
    if count >= MAX_CYCLES:
        raise HTTPException(400, f"You can keep at most {MAX_CYCLES} crop records. Delete an old one first.")
    item = {"owner_id": user.id, "cycle_id": uuid.uuid4().hex, "crop": body.crop, "variety": body.variety.strip(),
            "sown_on": body.sown_on.isoformat(), "area_acres": str(round(body.area_acres, 2)),
            "district": body.district, "stages": [], "created_at": datetime.now(timezone.utc).isoformat()}
    table("crops").put_item(Item=item)
    bg.add_task(audit.record, "crop.create", user.id, target=item["cycle_id"])
    return _out(item)


@router.post("/cycles/{cycle_id}/stages/{stage}", dependencies=[Depends(rate_limit("crop-photo", 30, 600))])
async def record_stage(cycle_id: str, stage: str, observed_on: date = Form(), note: str = Form("", max_length=300),
                       photo: UploadFile = File(...), user: CurrentUser = Depends(get_current_user)):
    item = _get(user.id, cycle_id)
    stages = item.get("stages", [])
    try:
        cal.validate_record(item["crop"], stage, date.fromisoformat(item["sown_on"]), observed_on, stages, _today())
    except cal.CalendarError as exc:
        raise HTTPException(422, str(exc))
    try:
        clean, ctype = storage.sanitize_image(await read_limited(photo))
    except storage.InvalidImage as exc:
        raise HTTPException(415, str(exc))
    check, predicted = _check_photo(item["crop"], clean)
    key = storage.put_image(f"reports/{user.id}/crop-{cycle_id}", clean, ctype)
    stages.append({"stage": stage, "observed_on": observed_on.isoformat(), "photo_key": key, "photo_check": check,
                   "predicted": predicted, "note": note.strip()})
    table("crops").update_item(Key={"owner_id": user.id, "cycle_id": cycle_id}, UpdateExpression="SET stages = :s",
                               ExpressionAttributeValues={":s": stages})
    item["stages"] = stages
    return _out(item)


@router.delete("/cycles/{cycle_id}/stages/{stage}")
def remove_stage(cycle_id: str, stage: str, user: CurrentUser = Depends(get_current_user)):
    """Only the latest stage can be removed, so the timeline always stays in order."""
    item = _get(user.id, cycle_id)
    stages = item.get("stages", [])
    if not stages or stages[-1]["stage"] != stage:
        raise HTTPException(409, "Only the most recent stage can be removed.")
    removed = stages.pop()
    if removed.get("photo_key") and removed["photo_key"] not in item.get("report_photo_keys", []):
        storage.delete_object(removed["photo_key"])
    table("crops").update_item(Key={"owner_id": user.id, "cycle_id": cycle_id}, UpdateExpression="SET stages = :s",
                               ExpressionAttributeValues={":s": stages})
    item["stages"] = stages
    return _out(item)


@router.post("/cycles/{cycle_id}/submit", dependencies=[Depends(rate_limit("report", 10, 600))])
def submit(cycle_id: str, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    item = _get(user.id, cycle_id)
    out = _out(item)
    if not out["canSubmit"]:
        names = [r["name"]["en"] for r in out["stages"] if r["stage"] in out["blockingStages"]]
        raise HTTPException(409, "Complete the timeline first: " + (", ".join(names) or "record the first stage") + ".")
    if out["recorded"] <= out["submittedStages"]:
        raise HTTPException(409, "Nothing new to send: record the next stage first.")
    crop = cal.get_crop(item["crop"])
    lines = [f"{r['name']['en']}: day {r['day']} (usual {r['start']}-{r['end']}) - {r['status'].replace('_', ' ')}"
             for r in out["stages"] if "day" in r]
    description = (f"Crop timeline for {crop['en']}{' (' + item['variety'] + ')' if item.get('variety') else ''}, "
                   f"{out['areaAcres']} acres, sown {item['sown_on']}.\n" + "\n".join(lines))
    issues = [r for r in out["stages"] if r["stage"] in out["issues"]]
    severity = "high" if any(r["status"] == "overdue" for r in issues) else "medium" if issues else "low"
    photo_keys = [s["photo_key"] for s in item["stages"] if s.get("photo_key")][-4:]
    now = datetime.now(timezone.utc).isoformat()
    report = {"owner_id": user.id, "report_id": uuid.uuid4().hex, "crop": crop["en"], "category": "crop_progress",
              "severity": severity, "description": description[:2000], "status": "open", "photo_keys": photo_keys,
              "created_at": now, "updated_at": now}
    if item.get("district"):
        report["district"] = item["district"]
    table("reports").put_item(Item=report)
    table("crops").update_item(
        Key={"owner_id": user.id, "cycle_id": cycle_id},
        UpdateExpression="SET report_id = :r, submitted_stages = :n, report_photo_keys = :k",
        ExpressionAttributeValues={":r": report["report_id"], ":n": out["recorded"],
                                   ":k": list(set(item.get("report_photo_keys", [])) | set(photo_keys))})
    bg.add_task(audit.record, "crop.submit", user.id, target=cycle_id)
    item.update(report_id=report["report_id"], submitted_stages=out["recorded"])
    return _out(item)


class CycleUpdate(ApiModel):
    sown_on: date


def _check_sown_on(crop: dict, sown_on: date) -> None:
    today = _today()
    if sown_on > today:
        raise HTTPException(422, "The sowing date cannot be in the future.")
    longest = crop["stages"][-1].end
    if (today - sown_on).days > longest + 60:
        raise HTTPException(422, f"This sowing date is more than {longest + 60} days ago; this crop would already "
                                 "be harvested. Start a record for the current season.")


@router.patch("/cycles/{cycle_id}")
def update_cycle(cycle_id: str, body: CycleUpdate, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    """Correct the sowing date. Only before any stage is recorded: stage dates and photo checks depend on it."""
    item = _get(user.id, cycle_id)
    if item.get("stages"):
        raise HTTPException(409, "Remove the recorded stages first, then change the sowing date.")
    _check_sown_on(cal.get_crop(item["crop"]), body.sown_on)
    item["sown_on"] = body.sown_on.isoformat()
    table("crops").update_item(Key={"owner_id": user.id, "cycle_id": cycle_id},
                               UpdateExpression="SET sown_on = :s", ExpressionAttributeValues={":s": item["sown_on"]})
    bg.add_task(audit.record, "crop.update", user.id, target=cycle_id)
    return _out(item)


@router.delete("/cycles/{cycle_id}", status_code=204)
def delete_cycle(cycle_id: str, bg: BackgroundTasks, user: CurrentUser = Depends(get_current_user)):
    item = _get(user.id, cycle_id)
    shared = set(item.get("report_photo_keys", []))
    for s in item.get("stages", []):
        if s.get("photo_key") and s["photo_key"] not in shared:
            storage.delete_object(s["photo_key"])
    table("crops").delete_item(Key={"owner_id": user.id, "cycle_id": cycle_id})
    bg.add_task(audit.record, "crop.delete", user.id, target=cycle_id)
    return Response(status_code=204)
