from boto3.dynamodb.conditions import Key

from app.db.dynamo import table
from tests.conftest import VALID, login, register


def test_delete_account_erases_data_and_frees_the_email(client):
    assert register(client).status_code == 201
    body = login(client).json()
    headers = {"Authorization": f"Bearer {body['accessToken']}"}
    uid = body["user"]["id"]
    client.post("/api/v1/inventory", headers=headers, json={"product_name": "Wheat", "category": "produce", "unit": "kg", "variety": "Sharbati", "quantity": 20, "price": 25})

    # Wrong password is refused and changes nothing.
    assert client.post("/api/v1/users/me/delete", headers=headers, json={"password": "wrong-password-1"}).status_code == 400
    assert table("users").get_item(Key={"pk": f"USER#{uid}"}).get("Item") is not None

    assert client.post("/api/v1/users/me/delete", headers=headers, json={"password": VALID["password"]}).status_code == 204

    assert table("users").get_item(Key={"pk": f"USER#{uid}"}).get("Item") is None
    assert table("users").get_item(Key={"pk": f"EMAIL#{VALID['email']}"}).get("Item") is None
    assert table("inventory").query(KeyConditionExpression=Key("owner_id").eq(uid))["Items"] == []
    assert login(client).status_code == 401
    assert client.get("/api/v1/users/me", headers=headers).status_code == 401  # the old access token no longer works
    assert register(client).status_code == 201  # the email can be used again


def test_startup_purge_removes_stored_identity_numbers(client):
    from app.services.users import purge_retired_identity_fields
    assert register(client).status_code == 201
    uid = login(client).json()["user"]["id"]
    # An account created before Aadhaar/PAN collection was removed.
    table("users").update_item(Key={"pk": f"USER#{uid}"},
                               UpdateExpression="SET aadhar_enc = :a, aadhar_masked = :m, pan_enc = :p",
                               ExpressionAttributeValues={":a": "enc", ":m": "XXXX-XXXX-0182", ":p": "enc"})
    assert purge_retired_identity_fields(apply=False) == 1  # dry run changes nothing
    assert "aadhar_enc" in table("users").get_item(Key={"pk": f"USER#{uid}"})["Item"]
    assert purge_retired_identity_fields() == 1
    stored = table("users").get_item(Key={"pk": f"USER#{uid}"})["Item"]
    assert not any(k.startswith(("aadhar", "pan_")) for k in stored)
    assert stored["email"] == VALID["email"]
    assert purge_retired_identity_fields() == 0  # idempotent
