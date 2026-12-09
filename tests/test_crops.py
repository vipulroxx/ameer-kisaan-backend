"""Crop timeline business rules: order, dates, photo checks, submission gating and advice."""
import io
from datetime import timedelta

from PIL import Image

from app.api import crops
from app.services import crop_calendar as cal
from tests.conftest import make_user

BASE = "/api/v1/crops"


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "green").save(buf, format="PNG")
    return buf.getvalue()


def _cycle(client, h, crop="maize", days_ago=40, **extra):
    sown = (crops._today() - timedelta(days=days_ago)).isoformat()
    r = client.post(f"{BASE}/cycles", headers=h, json={"crop": crop, "sownOn": sown, "areaAcres": 1.5,
                                                       "district": "Ranchi", **extra})
    assert r.status_code == 201, r.text
    return r.json()


def _record(client, h, cycle, stage, day):
    when = (crops._today() - timedelta(days=cycle["dayAfterSowing"] - day)).isoformat()
    return client.post(f"{BASE}/cycles/{cycle['id']}/stages/{stage}", headers=h, data={"observed_on": when},
                       files={"photo": ("p.png", _png(), "image/png")})


def test_calendar_is_served_in_both_languages(client):
    body = client.get(f"{BASE}/calendar").json()
    rice = next(c for c in body["crops"] if c["key"] == "rice")
    assert rice["name"]["hi"] == "धान" and rice["stages"][0]["kind"] == "germination"
    assert len(body["districts"]) == 24


def test_cycle_validation(client):
    h, _ = make_user(client, "asha@example.com")
    future = (crops._today() + timedelta(days=2)).isoformat()
    ok = {"crop": "rice", "sownOn": crops._today().isoformat(), "areaAcres": 1}
    assert client.post(f"{BASE}/cycles", headers=h, json={**ok, "sownOn": future}).status_code == 422
    assert client.post(f"{BASE}/cycles", headers=h, json={**ok, "crop": "unicorn"}).status_code == 422
    assert client.post(f"{BASE}/cycles", headers=h, json={**ok, "areaAcres": 0}).status_code == 422
    assert client.post(f"{BASE}/cycles", headers=h, json={**ok, "district": "Mumbai"}).status_code == 422
    old = (crops._today() - timedelta(days=400)).isoformat()
    assert client.post(f"{BASE}/cycles", headers=h, json={**ok, "sownOn": old}).status_code == 422
    assert client.post(f"{BASE}/cycles", headers=h, json=ok).status_code == 201


def test_stages_must_be_recorded_in_order_with_sane_dates(client):
    h, _ = make_user(client, "asha@example.com")
    c = _cycle(client, h, days_ago=40)
    r = _record(client, h, c, "knee_high", 30)
    assert r.status_code == 422 and "first" in r.json()["detail"]  # germination not recorded yet
    future = client.post(f"{BASE}/cycles/{c['id']}/stages/germination", headers=h,
                         data={"observed_on": (crops._today() + timedelta(days=1)).isoformat()},
                         files={"photo": ("p.png", _png(), "image/png")})
    assert future.status_code == 422
    assert _record(client, h, c, "germination", 0).status_code == 422  # day 0: too early to have sprouted
    assert _record(client, h, c, "germination", 6).status_code == 200
    assert _record(client, h, c, "knee_high", 5).status_code == 422  # before the previous stage
    assert _record(client, h, c, "germination", 7).status_code == 422  # already recorded
    bad = client.post(f"{BASE}/cycles/{c['id']}/stages/knee_high", headers=h, data={"observed_on": crops._today().isoformat()},
                      files={"photo": ("p.png", b"not an image", "image/png")})
    assert bad.status_code == 415


def test_submit_blocked_until_due_stages_are_done(client):
    h, _ = make_user(client, "asha@example.com")
    c = _cycle(client, h, days_ago=40)  # germination (4-10) and knee-high (25-35) are both due
    r = client.post(f"{BASE}/cycles/{c['id']}/submit", headers=h)
    assert r.status_code == 409
    c = _record(client, h, c, "germination", 6).json()
    assert not c["canSubmit"] and c["blockingStages"] == ["knee_high"]
    assert client.post(f"{BASE}/cycles/{c['id']}/submit", headers=h).status_code == 409
    c = _record(client, h, c, "knee_high", 39).json()  # late: usual window ends on day 35
    assert c["canSubmit"]
    knee = next(s for s in c["stages"] if s["stage"] == "knee_high")
    assert knee["status"] == "late" and "nitrogen" in knee["advice"]["en"] and knee["advice"]["hi"]
    sent = client.post(f"{BASE}/cycles/{c['id']}/submit", headers=h)
    assert sent.status_code == 200 and sent.json()["submittedReportId"]
    report = client.get("/api/v1/reports", headers=h).json()[0]
    assert report["category"] == "crop_progress" and "day 39" in report["description"] and report["photoUrls"]
    assert client.post(f"{BASE}/cycles/{c['id']}/submit", headers=h).status_code == 409  # nothing new


def test_overdue_stage_gets_rectification_advice():
    sown = crops._today() - timedelta(days=30)
    a = cal.analyse("rice", sown, [], crops._today())
    germ = a["stages"][0]
    assert germ["status"] == "overdue" and "re-sow" in germ["advice"]["en"]
    assert a["stages"][1]["status"] == "due" and not a["canSubmit"]


def test_wrong_crop_photo_is_not_ticked(client, monkeypatch):
    from app.ai import vision

    class Clf:
        version = "t"

        def predict(self, data, top_k=3):
            return [("Banana", 0.92), ("Coconut", 0.05), ("Tea", 0.01)]

    monkeypatch.setattr(vision, "get_classifier", lambda: Clf())
    h, _ = make_user(client, "asha@example.com")
    c = _cycle(client, h, days_ago=8)
    c = _record(client, h, c, "germination", 6).json()
    g = c["stages"][0]
    assert g["status"] == "needs_photo_check" and g["predicted"] == "Banana" and "does not look like" in g["advice"]["en"]
    assert not c["canSubmit"]
    # Remove it and upload a real maize photo instead.
    assert client.delete(f"{BASE}/cycles/{c['id']}/stages/germination", headers=h).status_code == 200
    monkeypatch.setattr(vision, "get_classifier", lambda: type("C", (), {
        "predict": lambda self, d, top_k=3: [("Maize", 0.7), ("Jowar", 0.2), ("Wheat", 0.1)]})())
    c = _record(client, h, c, "germination", 6).json()
    assert c["stages"][0]["status"] == "on_time" and c["stages"][0]["photoCheck"] == "ok" and c["canSubmit"]


def test_only_latest_stage_can_be_removed_and_records_are_private(client):
    h, _ = make_user(client, "asha@example.com")
    other, _ = make_user(client, "bina@example.com")
    c = _cycle(client, h, days_ago=40)
    _record(client, h, c, "germination", 6)
    _record(client, h, c, "knee_high", 30)
    assert client.delete(f"{BASE}/cycles/{c['id']}/stages/germination", headers=h).status_code == 409
    assert client.get(f"{BASE}/cycles", headers=other).json() == []
    assert client.delete(f"{BASE}/cycles/{c['id']}", headers=other).status_code == 404
    assert client.delete(f"{BASE}/cycles/{c['id']}", headers=h).status_code == 204
    assert client.get(f"{BASE}/cycles", headers=h).json() == []


def test_crop_calendar_doc_is_in_sync():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_crop_calendar_doc.py"
    spec = importlib.util.spec_from_file_location("doc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.OUT.read_text(encoding="utf-8") == mod.render(), "run scripts/build_crop_calendar_doc.py"


def test_identity_formats(client):
    from tests.conftest import register
    # Retired identity fields are ignored rather than rejected, so old app builds still register.
    assert register(client, aadharId="2345-6789-0172").status_code == 201
    assert register(client, panCardNumber="BQRXK4821F", email="old-build@example.com").status_code == 201
    assert register(client, farmId="12345678901", email="farmerid@example.com").status_code == 201  # AgriStack


def test_inventory_categories_units_and_dates(client, auth_headers):
    base = {"productName": "Paddy", "variety": "Naveen", "quantity": 12, "price": 2300}
    r = client.post("/api/v1/inventory", headers=auth_headers, json={**base, "category": "produce", "unit": "quintal"})
    assert r.status_code == 201 and r.json()["unit"] == "quintal"
    assert client.post("/api/v1/inventory", headers=auth_headers, json={**base, "unit": "bags"}).status_code == 422
    future = (crops._today() + timedelta(days=10)).isoformat()
    assert client.post("/api/v1/inventory", headers=auth_headers, json={**base, "harvestDate": future}).status_code == 422


def test_sowing_date_can_be_corrected_until_a_stage_is_recorded(client):
    h, _ = make_user(client, "fix-sowing@example.com")
    c = _cycle(client, h, crop="rice", days_ago=0)
    earlier = (crops._today() - timedelta(days=12)).isoformat()
    r = client.patch(f"{BASE}/cycles/{c['id']}", json={"sownOn": earlier}, headers=h)
    assert r.status_code == 200 and r.json()["sownOn"] == earlier and r.json()["dayAfterSowing"] == 12
    future = (crops._today() + timedelta(days=5)).isoformat()
    assert client.patch(f"{BASE}/cycles/{c['id']}", json={"sownOn": future}, headers=h).status_code == 422
    assert _record(client, h, r.json(), "germination", 6).status_code == 200
    assert client.patch(f"{BASE}/cycles/{c['id']}", json={"sownOn": earlier}, headers=h).status_code == 409
