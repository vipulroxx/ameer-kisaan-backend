"""Identity numbers never reach other members, registration needs no phone, audit logs expire."""
import time

from app.db.dynamo import table
from app.services import users
from tests.conftest import VALID, make_user

POSTS = "/api/v1/forum/posts"


def test_forum_posts_replies_and_edits_have_identity_numbers_removed(client):
    h, _ = make_user(client, "asha@example.com")
    text = "My aadhaar is 2345 6789 0172, PAN BQRXK4821F, call 9876543210 or asha@example.com. Paddy is yellow."
    post = client.post(POSTS, headers=h, json={"text": text}).json()
    for leaked in ("2345 6789 0172", "BQRXK4821F", "9876543210", "asha@example.com"):
        assert leaked not in post["text"]
    assert "Paddy is yellow" in post["text"]
    reply = client.post(f"{POSTS}/{post['id']}/replies", headers=h, json={"text": "PAN BQRXK4821F"}).json()
    assert "BQRXK4821F" not in reply["text"]
    edited = client.put(f"{POSTS}/{post['id']}", headers=h, json={"text": "Aadhaar 234567890172"}).json()
    assert "234567890172" not in edited["text"]
    stored = str(table("forum").scan()["Items"])
    assert "BQRXK4821F" not in stored and "2345 6789 0172" not in stored


def test_report_description_has_identity_numbers_removed(client):
    h, uid = make_user(client, "asha@example.com")
    r = client.post("/api/v1/reports", headers=h, data={
        "crop": "Rice", "category": "pest", "description": "Leaves eaten. My Aadhaar 2345 6789 0172, PAN BQRXK4821F"})
    assert r.status_code == 201, r.text
    stored = table("reports").scan()["Items"][0]["description"]
    assert "2345 6789 0172" not in stored and "BQRXK4821F" not in stored and "Leaves eaten" in stored


def test_existing_free_text_is_cleaned_at_startup(client):
    h, uid = make_user(client, "asha@example.com")
    table("forum").put_item(Item={"pk": "POST#old", "sk": "META", "feed": "ALL", "created_at": "2026-01-01",
                                  "post_id": "old", "text": "Call 9876543210, aadhaar 2345 6789 0172",
                                  "author_id": uid, "author_name": "A", "likes": 0, "reply_count": 0})
    table("reports").put_item(Item={"owner_id": uid, "report_id": "r1", "description": "PAN BQRXK4821F",
                                    "status": "open", "created_at": "2026-01-01"})
    assert users.redact_stored_free_text() == 2
    assert "9876543210" not in table("forum").get_item(Key={"pk": "POST#old", "sk": "META"})["Item"]["text"]
    assert "BQRXK4821F" not in table("reports").get_item(Key={"owner_id": uid, "report_id": "r1"})["Item"]["description"]
    assert users.redact_stored_free_text() == 0  # idempotent


def test_phone_number_is_optional_and_can_be_removed(client):
    data = {k: v for k, v in VALID.items() if k != "phoneNumber"}
    r = client.post("/api/v1/auth/register", json={**data, "email": "nophone@example.com"})
    assert r.status_code == 201, r.text
    h, _ = make_user(client, "asha@example.com")
    me = client.patch("/api/v1/users/me", headers=h, json={"phoneNumber": "", "username": "Asha Devi"})
    assert me.status_code == 200, me.text
    assert me.json()["phoneNumber"] is None and me.json()["username"] == "Asha Devi"
    assert client.patch("/api/v1/users/me", headers=h, json={"phoneNumber": "12345"}).status_code == 422


def test_audit_events_expire_after_a_year(client):
    make_user(client, "asha@example.com")
    events = table("audit").scan()["Items"]
    assert events and all(int(e["expires_at"]) > time.time() + 360 * 86400 for e in events)
