import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest

from app.api import google
from app.core.config import get_settings
from app.services import users
from tests.conftest import VALID, login, register

URL = "/api/v1/auth/google"


@pytest.fixture
def on(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "google_client_id", "cid")
    monkeypatch.setattr(s, "google_client_secret", "shh")


def sign_in(client, monkeypatch, next_="", state=None, **claims):
    r = client.get(URL, params={"next": next_}, follow_redirects=False)
    q = {k: v[0] for k, v in parse_qs(urlparse(r.headers["location"]).query).items()}
    body = {"sub": "g1", "aud": "cid", "iss": "https://accounts.google.com", "exp": time.time() + 600, "nonce": q["nonce"],
            "email": "ramesh@example.com", "email_verified": True, "name": "रमेश <b>Kumar</b>", **claims}
    token = jwt.encode(body, "x" * 32, algorithm="HS256")
    monkeypatch.setattr(google.httpx, "post", lambda url, **kw: httpx.Response(
        200, json={"id_token": token}, request=httpx.Request("POST", url)))
    return client.get(f"{URL}/callback", params={"code": "c", "state": state or q["state"]}, follow_redirects=False)


def me(client):
    return client.post("/api/v1/auth/refresh", headers={"X-Requested-With": "ameer-kisaan"})


def test_off_without_keys(client):
    assert client.get("/api/v1/auth/providers").json() == {"google": False}
    assert client.get(URL, follow_redirects=False).status_code == 404
    assert client.get(f"{URL}/callback").status_code == 404


def test_new_person_gets_an_account_and_returns_to_their_screen(client, on, monkeypatch):
    assert client.get("/api/v1/auth/providers").json() == {"google": True}
    r = sign_in(client, monkeypatch, "/app/forum")
    assert r.headers["location"].endswith("/app/forum")
    user = me(client).json()["user"]
    assert user["email"] == "ramesh@example.com" and user["role"] == "user" and user["hasPassword"] is False
    assert user["username"] == "रमेश bKumarb"
    assert login(client).status_code == 401  # no password to guess
    sign_in(client, monkeypatch)
    assert me(client).json()["user"]["id"] == user["id"]


@pytest.mark.parametrize("bad", [
    {"state": "forged"}, {"nonce": "other"}, {"aud": "another-app"}, {"iss": "https://evil.example"},
    {"exp": 1}, {"email_verified": False}, {"email_verified": "false"}, {"email": ""}])
def test_bad_replies_are_refused(client, on, monkeypatch, bad):
    r = sign_in(client, monkeypatch, **bad)
    assert r.headers["location"].endswith("/login?google=failed")
    assert me(client).status_code == 401
    assert users.get_user_by_email(VALID["email"]) is None


def test_missing_cookie_is_refused(client, on):
    r = client.get(f"{URL}/callback", params={"code": "c", "state": "s"}, follow_redirects=False)
    assert r.headers["location"].endswith("/login?google=failed")


def test_never_redirects_to_another_site(client, on, monkeypatch):
    for target in ("https://evil.example", "//evil.example", "/app/x/../../evil", "/app/today\n"):
        assert sign_in(client, monkeypatch, target).headers["location"].endswith("/app")


def test_linking_ends_the_old_password_and_sessions(client, on, monkeypatch):
    # Emails are not checked at sign-up, so someone else may have registered this one first.
    register(client)
    login(client)
    old = client.cookies.get("ak_refresh")
    uid = users.get_user_by_email(VALID["email"])["id"]
    sign_in(client, monkeypatch)
    assert me(client).json()["user"]["id"] == uid
    assert login(client).status_code == 401
    with pytest.raises(users.AuthError):
        users.rotate_session(old)


def test_a_different_google_account_or_disabled_user_is_refused(client, on, monkeypatch):
    sign_in(client, monkeypatch)
    assert "failed" in sign_in(client, monkeypatch, sub="g2").headers["location"]
    users.update_profile(users.get_user_by_email(VALID["email"])["id"], {"disabled": True})
    assert "failed" in sign_in(client, monkeypatch).headers["location"]


def test_google_account_is_deleted_by_typing_its_email(client, on, monkeypatch):
    sign_in(client, monkeypatch)
    headers = {"Authorization": f"Bearer {me(client).json()['accessToken']}"}
    delete = lambda text: client.post("/api/v1/users/me/delete", headers=headers, json={"password": text}).status_code  # noqa: E731
    assert delete("someone@example.com") == 400
    assert delete("Ramesh@Example.com") == 204
