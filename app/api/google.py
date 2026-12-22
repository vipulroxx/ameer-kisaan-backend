"""Continue with Google (OpenID Connect, authorization code flow with PKCE).

The whole exchange happens on the server, so the web app loads no Google script and its
Content-Security-Policy stays strict. Off until GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are set.
"""
import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import APIRouter, BackgroundTasks, Cookie, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.api.auth import _set_refresh_cookie
from app.core import audit
from app.core.config import get_settings
from app.core.deps import rate_limit
from app.core.middleware import client_ip
from app.services import users

log = logging.getLogger(__name__)
router = APIRouter()

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105 - an address, not a secret
ISSUERS = ["https://accounts.google.com", "accounts.google.com"]
FLOW_COOKIE = "ak_google"
SAFE_NEXT = re.compile(r"/app/[a-z]{1,20}")  # only our own screens, never another site


def _enabled() -> bool:
    s = get_settings()
    return bool(s.google_client_id and s.google_client_secret)


def _site() -> str:
    return get_settings().cors_origins[0].rstrip("/")


def _path() -> str:
    return f"{get_settings().api_prefix}/auth/google"


def _failed() -> RedirectResponse:
    r = RedirectResponse(f"{_site()}/login?google=failed", status_code=303)
    r.delete_cookie(FLOW_COOKIE, path=_path())
    return r


def _exchange(code: str, verifier: str) -> dict:
    s = get_settings()
    r = httpx.post(TOKEN_URL, timeout=10.0, data={
        "grant_type": "authorization_code", "code": code, "code_verifier": verifier,
        "client_id": s.google_client_id, "client_secret": s.google_client_secret,
        "redirect_uri": f"{_site()}{_path()}/callback"})
    r.raise_for_status()
    # The token comes straight from Google over TLS, which OpenID Connect (3.1.3.7) accepts in
    # place of checking the signature. Audience, issuer and expiry are still enforced.
    return jwt.decode(r.json()["id_token"], audience=s.google_client_id, issuer=ISSUERS, leeway=30, options={
        "verify_signature": False, "verify_exp": True, "verify_aud": True, "verify_iss": True,
        "require": ["exp", "aud", "iss", "sub"]})


@router.get("/auth/providers")
def providers():
    return {"google": _enabled()}


@router.get("/auth/google", dependencies=[Depends(rate_limit("google", 20, 60))])
def start(next: str = ""):
    if not _enabled():
        raise HTTPException(404, "Not Found")
    s = get_settings()
    flow = {"state": secrets.token_urlsafe(24), "nonce": secrets.token_urlsafe(24), "verifier": secrets.token_urlsafe(48),
            "next": next if SAFE_NEXT.fullmatch(next) else "/app"}
    challenge = base64.urlsafe_b64encode(hashlib.sha256(flow["verifier"].encode()).digest()).rstrip(b"=").decode()
    r = RedirectResponse(AUTH_URL + "?" + urlencode({
        "client_id": s.google_client_id, "redirect_uri": f"{_site()}{_path()}/callback", "response_type": "code",
        "scope": "openid email profile", "state": flow["state"], "nonce": flow["nonce"],
        "code_challenge": challenge, "code_challenge_method": "S256", "prompt": "select_account"}), status_code=303)
    # Lax, not Strict: the browser must send it when Google redirects back here.
    r.set_cookie(FLOW_COOKIE, base64.urlsafe_b64encode(json.dumps(flow).encode()).decode(), max_age=600,
                 httponly=True, secure=s.cookie_secure, samesite="lax", path=_path())
    return r


@router.get("/auth/google/callback", dependencies=[Depends(rate_limit("google", 20, 60))])
def callback(request: Request, bg: BackgroundTasks, code: str = "", state: str = "",
             ak_google: str | None = Cookie(default=None)):
    if not _enabled():
        raise HTTPException(404, "Not Found")
    try:
        flow = json.loads(base64.urlsafe_b64decode(ak_google or ""))
        if not code or not hmac.compare_digest(flow["state"].encode(), state.encode()):
            return _failed()
        claims = _exchange(code, flow["verifier"])
        if not hmac.compare_digest(str(claims.get("nonce", "")).encode(), flow["nonce"].encode()):
            return _failed()
        if claims.get("email_verified") is not True or not claims.get("email"):
            return _failed()
        user = users.google_user(claims["sub"], claims["email"], claims.get("name") or "")
    except (ValueError, KeyError, TypeError, AttributeError, httpx.HTTPError, jwt.PyJWTError, users.AuthError) as exc:
        log.warning("google sign-in failed: %s", type(exc).__name__)
        bg.add_task(audit.record, "auth.google", None, ip=client_ip(request), outcome="failure")
        r = _failed()
        r.background = bg
        return r
    bg.add_task(audit.record, "auth.google", user["id"], ip=client_ip(request))
    target = flow["next"] if SAFE_NEXT.fullmatch(str(flow.get("next"))) else "/app"
    r = RedirectResponse(f"{_site()}{target}", status_code=303, background=bg)
    r.delete_cookie(FLOW_COOKIE, path=_path())
    _set_refresh_cookie(r, users.start_session(user["id"]))
    return r
