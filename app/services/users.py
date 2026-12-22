"""User accounts, login lockout and refresh-token sessions."""
import contextlib
import time
import unicodedata
import uuid
from datetime import datetime, timezone

from boto3.dynamodb.conditions import Attr, Key
from botocore.exceptions import ClientError

from app.core import security
from app.core.config import get_settings
from app.db import storage
from app.db.dynamo import dynamodb, table


class AuthError(Exception):
    """Raised for any authentication failure. The message is safe to show users."""


class AccountLocked(AuthError):
    pass


class EmailTaken(Exception):
    pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_ms() -> int:
    """Session cut-offs use milliseconds so a re-login right after a cut-off is not revoked by it."""
    time.sleep(0.002)  # guarantee strictly increasing values within one process
    return int(time.time() * 1000)


def normalize_email(email: str) -> str:
    return email.strip().lower()


# --- Users ------------------------------------------------------------------

def create_user(data: dict) -> dict:
    s = get_settings()
    email = normalize_email(data["email"])
    user_id = uuid.uuid4().hex
    item = {
        "pk": f"USER#{user_id}",
        "id": user_id,
        "email": email,
        "username": data["username"],
        "phone_number": data.get("phone_number") or None,
        "user_type": data.get("user_type", "Farmer"),
        "role": "user",  # never taken from the request: admins are promoted explicitly
        "preferred_crops": data.get("preferred_crops") or [],
        "farm_id": data.get("farm_id"),
        "password_hash": security.hash_password(data["password"]) if data.get("password") else None,
        "google_sub": data.get("google_sub"),
        "sessions_valid_after": 0,
        "disabled": False,
        "created_at": _now_iso(),
    }
    item = {k: v for k, v in item.items() if v is not None}

    # The resource's client serialises plain Python values for us.
    client = dynamodb().meta.client
    users = s.table("users")
    try:
        # Both writes succeed or neither does: the EMAIL# lock guarantees uniqueness.
        client.transact_write_items(TransactItems=[
            {"Put": {"TableName": users, "Item": item, "ConditionExpression": "attribute_not_exists(pk)"}},
            {"Put": {"TableName": users, "Item": {"pk": f"EMAIL#{email}", "user_id": user_id},
                     "ConditionExpression": "attribute_not_exists(pk)"}},
        ])
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "TransactionCanceledException":
            raise EmailTaken() from exc
        raise
    return item


def get_user(user_id: str) -> dict | None:
    return table("users").get_item(Key={"pk": f"USER#{user_id}"}, ConsistentRead=True).get("Item")


def get_user_by_email(email: str) -> dict | None:
    lock = table("users").get_item(Key={"pk": f"EMAIL#{normalize_email(email)}"}, ConsistentRead=True).get("Item")
    return get_user(lock["user_id"]) if lock else None


def to_public(user: dict) -> dict:
    return {
        "id": user["id"], "username": user["username"], "email": user["email"],
        "phone_number": user.get("phone_number"), "user_type": user.get("user_type", "Farmer"),
        "role": user.get("role", "user"), "preferred_crops": list(user.get("preferred_crops", [])),
        "farm_id": user.get("farm_id"), "created_at": user["created_at"],
        "disabled": bool(user.get("disabled", False)), "has_password": bool(user.get("password_hash")),
    }


def display_name(user_id: str) -> str:
    u = get_user(user_id)
    return u["username"] if u else "Former member"


def update_profile(user_id: str, changes: dict) -> dict:
    remove = [k for k, v in changes.items() if v == "" and k == "phone_number"]  # optional: "" deletes it
    changes = {k: v for k, v in changes.items() if v is not None and k not in remove}
    if not changes and not remove:
        return get_user(user_id)
    names = {f"#{k}": k for k in [*changes, *remove]}
    values = {f":{k}": v for k, v in changes.items()}
    expr = " ".join(filter(None, [
        "SET " + ", ".join(f"#{k} = :{k}" for k in changes) if changes else "",
        "REMOVE " + ", ".join(f"#{k}" for k in remove) if remove else "",
    ]))
    kwargs = {"ExpressionAttributeValues": values} if values else {}
    return table("users").update_item(
        Key={"pk": f"USER#{user_id}"}, UpdateExpression=expr, ExpressionAttributeNames=names,
        ConditionExpression="attribute_exists(pk)", ReturnValues="ALL_NEW", **kwargs,
    )["Attributes"]


def set_password(user_id: str, new_password: str) -> None:
    # Bumping sessions_valid_after signs out every other device.
    table("users").update_item(
        Key={"pk": f"USER#{user_id}"},
        UpdateExpression="SET password_hash = :h, sessions_valid_after = :t",
        ExpressionAttributeValues={":h": security.hash_password(new_password), ":t": _now_ms()},
    )


def set_sessions_cutoff(user_id: str) -> None:
    """Invalidate every refresh session issued before now (used on role change / disable)."""
    table("users").update_item(Key={"pk": f"USER#{user_id}"}, UpdateExpression="SET sessions_valid_after = :t",
                               ExpressionAttributeValues={":t": _now_ms()})


def list_users(limit: int = 50, cursor: str | None = None) -> tuple[list[dict], str | None]:
    """One page of user profiles. The table also holds EMAIL# uniqueness locks, and Limit
    counts items before the filter, so keep scanning until the page is full or the table ends."""
    items: list[dict] = []
    start = {"pk": cursor} if cursor else None
    while True:
        kwargs = {"FilterExpression": Attr("pk").begins_with("USER#"), "Limit": max(limit - len(items), 1) * 2}
        if start:
            kwargs["ExclusiveStartKey"] = start
        resp = table("users").scan(**kwargs)
        for it in resp.get("Items", []):
            if len(items) < limit:
                items.append(it)
                last = it["pk"]
            else:
                return items, last  # page full; continue after the last user we returned
        start = resp.get("LastEvaluatedKey")
        if not start:
            return items, None
        if len(items) >= limit:
            return items, items[-1]["pk"]


# --- Login with lockout -----------------------------------------------------

def authenticate(email: str, password: str) -> dict:
    s = get_settings()
    email = normalize_email(email)
    sessions = table("sessions")
    fail_key = {"pk": f"LOGINFAIL#{email}"}
    now = int(time.time())

    fails = sessions.get_item(Key=fail_key, ConsistentRead=True).get("Item")
    if fails and int(fails.get("locked_until", 0)) > now:
        raise AccountLocked("Too many failed attempts. Try again later.")

    user = get_user_by_email(email)
    ok = security.verify_password(password, user.get("password_hash") if user else None)
    if not ok or user.get("disabled"):
        count = sessions.update_item(
            Key=fail_key,
            UpdateExpression="ADD attempts :one SET expires_at = :exp",
            ExpressionAttributeValues={":one": 1, ":exp": now + s.login_lockout_minutes * 60},
            ReturnValues="UPDATED_NEW",
        )["Attributes"]["attempts"]
        if count >= s.login_max_attempts:
            sessions.update_item(Key=fail_key, UpdateExpression="SET locked_until = :u, attempts = :z",
                                 ExpressionAttributeValues={":u": now + s.login_lockout_minutes * 60, ":z": 0})
        raise AuthError("Invalid email or password.")

    sessions.delete_item(Key=fail_key)
    if security.needs_rehash(user["password_hash"]):
        table("users").update_item(Key={"pk": user["pk"]}, UpdateExpression="SET password_hash = :h",
                                   ExpressionAttributeValues={":h": security.hash_password(password)})
    return user


# --- Continue with Google -----------------------------------------------------

def _name_from_google(name: str) -> str:
    # Same characters as the sign-up form; marks (M) keep Hindi vowel signs.
    kept = "".join(c for c in name if unicodedata.category(c)[0] in "LMN" or c in " .'-_").strip()[:40].strip()
    return kept if len(kept) >= 3 else "Kisaan"


def google_user(sub: str, email: str, name: str) -> dict:
    """The account for someone Google has just confirmed owns `email`, created on first use.

    Sign-up does not verify emails, so an existing password account may have been made by someone
    else. Linking therefore drops its password and signs out every device: only the owner stays in.
    """
    user = get_user_by_email(email)
    if not user:
        try:
            return create_user({"email": email, "username": _name_from_google(name), "google_sub": sub})
        except EmailTaken:
            user = get_user_by_email(email)  # the same person, in another tab
    if not user or user.get("disabled") or user.get("google_sub", sub) != sub:
        raise AuthError("This account cannot be used with Google.")
    if not user.get("google_sub"):
        table("users").update_item(
            Key={"pk": user["pk"]},
            UpdateExpression="SET google_sub = :s, sessions_valid_after = :t REMOVE password_hash",
            ExpressionAttributeValues={":s": sub, ":t": _now_ms()})
        user = get_user(user["id"])
    return user


# --- Refresh-token sessions with rotation and reuse detection ---------------

def start_session(user_id: str) -> str:
    family = uuid.uuid4().hex
    exp = int(time.time()) + get_settings().refresh_token_ttl_days * 86400
    table("sessions").put_item(Item={"pk": f"FAMILY#{family}", "user_id": user_id, "revoked": False,
                                     "created_at": _now_ms(), "expires_at": exp})
    return _issue_refresh(user_id, family, exp)


def _issue_refresh(user_id: str, family: str, family_exp: int) -> str:
    token = security.new_refresh_token()
    exp = min(int(time.time()) + get_settings().refresh_token_ttl_days * 86400, family_exp)
    table("sessions").put_item(Item={"pk": f"REFRESH#{security.hash_token(token)}", "user_id": user_id,
                                     "family": family, "used": False, "expires_at": exp})
    return token


def rotate_session(token: str) -> tuple[dict, str]:
    """Exchange a refresh token for a new one. Each token works exactly once.

    If an already-used token is presented, someone has a stolen copy: the whole
    session family is revoked, signing out both the attacker and the victim.
    """
    sessions = table("sessions")
    now = int(time.time())
    rec = sessions.get_item(Key={"pk": f"REFRESH#{security.hash_token(token)}"}, ConsistentRead=True).get("Item")
    if not rec or int(rec["expires_at"]) < now:
        raise AuthError("Session expired. Please log in again.")
    fam = sessions.get_item(Key={"pk": f"FAMILY#{rec['family']}"}, ConsistentRead=True).get("Item")
    if not fam or fam.get("revoked"):
        raise AuthError("Session expired. Please log in again.")
    if rec.get("used"):
        revoke_family(rec["family"])
        raise AuthError("Session reuse detected. Please log in again.")
    try:
        sessions.update_item(Key={"pk": rec["pk"]}, UpdateExpression="SET used = :t",
                             ConditionExpression="used = :f", ExpressionAttributeValues={":t": True, ":f": False})
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
            revoke_family(rec["family"])
            raise AuthError("Session reuse detected. Please log in again.") from exc
        raise

    user = get_user(rec["user_id"])
    if not user or user.get("disabled") or int(fam["created_at"]) < int(user.get("sessions_valid_after", 0)):
        revoke_family(rec["family"])
        raise AuthError("Session expired. Please log in again.")
    return user, _issue_refresh(user["id"], rec["family"], int(fam["expires_at"]))


def revoke_family(family: str) -> None:
    table("sessions").update_item(Key={"pk": f"FAMILY#{family}"}, UpdateExpression="SET revoked = :t",
                                  ExpressionAttributeValues={":t": True})


def end_session(token: str) -> str | None:
    rec = table("sessions").get_item(Key={"pk": f"REFRESH#{security.hash_token(token)}"}).get("Item")
    if rec:
        revoke_family(rec["family"])
        return rec["user_id"]
    return None


# --- Account deletion ---------------------------------------------------------

# Per-farmer tables: (table, owner attribute, sort attribute).
_OWNED_TABLES = [("inventory", "owner_id", "item_id"), ("crops", "owner_id", "cycle_id"),
                 ("reports", "owner_id", "report_id"), ("chat", "user_id", "message_id")]


def _photo_keys(item: dict) -> set[str]:
    keys = set(item.get("photo_keys") or []) | set(item.get("report_photo_keys") or [])
    if item.get("photo_key"):
        keys.add(item["photo_key"])
    keys |= {s["photo_key"] for s in item.get("stages") or [] if s.get("photo_key")}
    return keys


def _erase_partition(name: str, owner_attr: str, sort_attr: str, owner: str) -> None:
    t = table(name)
    kwargs = {"KeyConditionExpression": Key(owner_attr).eq(owner)}
    while True:
        page = t.query(**kwargs)
        for item in page.get("Items", []):
            for key in _photo_keys(item):
                with contextlib.suppress(Exception):  # a missing photo must not stop the erasure
                    storage.delete_object(key)
            t.delete_item(Key={owner_attr: owner, sort_attr: item[sort_attr]})
        if "LastEvaluatedKey" not in page:
            return
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]


def delete_account(user_id: str) -> None:
    """Erase a farmer's account and the data keyed to it.

    Sessions are cut off first so nothing can act while data is removed. The account record is removed
    last, so a failure part-way can be retried. Forum posts stay (they show as "Former member", as
    they already do for removed accounts). Audit entries are kept for security review.
    """
    user = get_user(user_id)
    if not user:
        return
    set_sessions_cutoff(user_id)
    for name, owner_attr, sort_attr in _OWNED_TABLES:
        _erase_partition(name, owner_attr, sort_attr, user_id)
    table("users").delete_item(Key={"pk": f"EMAIL#{normalize_email(user['email'])}"})
    table("users").delete_item(Key={"pk": f"USER#{user_id}"})


# --- Retired identity numbers -------------------------------------------------

RETIRED_IDENTITY_FIELDS = ["aadhar_enc", "aadhar_masked", "pan_enc", "pan_masked"]


def purge_retired_identity_fields(apply: bool = True) -> int:
    """Remove Aadhaar and PAN values stored before the app stopped collecting them.

    Runs at every startup (free hosting has no shell for one-off jobs). Idempotent: once the values are
    gone it only scans. Returns how many accounts held them.
    """
    users = table("users")
    found = 0
    kwargs = {}
    while True:
        page = users.scan(**kwargs)
        for item in page.get("Items", []):
            present = [f for f in RETIRED_IDENTITY_FIELDS if f in item]
            if not present:
                continue
            found += 1
            if apply:
                users.update_item(Key={"pk": item["pk"]}, UpdateExpression="REMOVE " + ", ".join(present))
        if "LastEvaluatedKey" not in page:
            return found
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]



def redact_stored_free_text(apply: bool = True) -> int:
    """Remove identity numbers already saved in forum posts and replies (all kinds: everyone sees
    them) and in report descriptions (Aadhaar and PAN). Runs at startup; idempotent."""
    from app.ai.guardrails import IDENTITY_NUMBERS, redact_pii
    changed = 0
    for name, field, kinds, key_attrs in (("forum", "text", None, ("pk", "sk")),
                                          ("reports", "description", IDENTITY_NUMBERS, ("owner_id", "report_id"))):
        t, kwargs = table(name), {}
        while True:
            page = t.scan(**kwargs)
            for item in page.get("Items", []):
                value = item.get(field)
                if not isinstance(value, str):
                    continue
                clean, found = redact_pii(value, kinds)
                if found:
                    changed += 1
                    if apply:
                        t.update_item(Key={k: item[k] for k in key_attrs}, UpdateExpression="SET #f = :v",
                                      ExpressionAttributeNames={"#f": field}, ExpressionAttributeValues={":v": clean})
            if "LastEvaluatedKey" not in page:
                break
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return changed
