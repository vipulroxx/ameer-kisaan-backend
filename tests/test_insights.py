from datetime import timedelta

from app.api import crops
from app.core.config import get_settings
from tests.conftest import make_user

BASE = "/api/v1"


def _seed(client):
    h, _ = make_user(client, "grower@example.com")
    sown = (crops._today() - timedelta(days=30)).isoformat()
    assert client.post(f"{BASE}/crops/cycles", headers=h, json={"crop": "rice", "sownOn": sown, "areaAcres": 2}).status_code == 201
    client.post(f"{BASE}/inventory", headers=h, json={"productName": "Paddy", "variety": "MTU", "quantity": 10,
                                                      "unit": "quintal", "price": 2300})
    client.post(f"{BASE}/forum/posts", headers=h, json={"text": "Which seed is best for upland paddy this year?"})
    client.post(f"{BASE}/assistant/ask", headers=h, json={"question": "धान में कीट लगा है, क्या करें?"})
    return h


def test_daily_report_is_admin_only_and_has_no_identities(client):
    _seed(client)
    farmer, _ = make_user(client, "farmer2@example.com")
    assert client.get(f"{BASE}/admin/insights", headers=farmer).status_code == 403
    admin, _ = make_user(client, "boss@example.com", admin=True)
    r = client.get(f"{BASE}/admin/insights", headers=admin)
    assert r.status_code == 200
    body = r.json()
    assert body["users"]["total"] == 3 and body["users"]["newToday"] == 3
    assert body["crops"]["active"] == 1 and body["crops"]["acres"] == 2.0
    value = body["crops"]["expectedValue"]["rows"][0]
    assert value["crop"] == "rice" and value["quintals"] == 24.0 and value["netRs"] == 24 * 2369 - 2 * 20000
    assert body["inventory"]["valueRs"] == 23000
    assert body["ai"]["questionsToday"] == 1 and body["ai"]["hindiPct"] == 100.0
    assert {"key": "pest", "count": 1} in body["ai"]["topics7d"]
    assert body["forum"]["posts"] == 1 and body["forum"]["unanswered7d"] == 1
    assert body["activity"]["dailyActive"] >= 1 and len(body["trend"]) == 14
    text = r.text.lower()
    for secret in ("grower@", "farmer2@", "boss@", "example.com"):
        assert secret not in text  # counted, never listed


def test_snapshot_needs_the_cron_token_and_feeds_history(client, monkeypatch):
    _seed(client)
    assert client.post(f"{BASE}/admin/insights/snapshot").status_code == 404  # switched off by default
    monkeypatch.setattr(get_settings(), "insights_cron_token", "t" * 40)
    assert client.post(f"{BASE}/admin/insights/snapshot", headers={"X-Cron-Token": "wrong"}).status_code == 404
    r = client.post(f"{BASE}/admin/insights/snapshot", headers={"X-Cron-Token": "t" * 40})
    assert r.status_code == 200 and set(r.json()) == {"day", "headline", "alerts"}
    admin, _ = make_user(client, "boss@example.com", admin=True)
    hist = client.get(f"{BASE}/admin/insights/history", headers=admin).json()["items"]
    assert hist[-1]["day"] == r.json()["day"] and "users" in hist[-1]


def test_bad_day_is_rejected(client):
    admin, _ = make_user(client, "boss@example.com", admin=True)
    assert client.get(f"{BASE}/admin/insights?day=2099-01-01", headers=admin).status_code == 422
    assert client.get(f"{BASE}/admin/insights?day=nope", headers=admin).status_code == 422


def test_the_server_saves_yesterdays_report_by_itself_once(client):
    from app.services import insights
    _seed(client)
    day = insights.ensure_daily_snapshot()
    assert day == (insights.today_ist() - timedelta(days=1)).isoformat()
    assert insights.ensure_daily_snapshot() is None  # already saved
    admin, _ = make_user(client, "boss@example.com", admin=True)
    past = client.get(f"{BASE}/admin/insights?day={day}", headers=admin).json()
    assert past["day"] == day and "crops" in past
    hist = client.get(f"{BASE}/admin/insights/history", headers=admin).json()["items"]
    assert hist[-1]["day"] == day and "alertCount" in hist[-1]
