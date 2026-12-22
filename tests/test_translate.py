"""Saved chats follow the app's language, without changing facts or sending farm records to the AI."""
import re

import pytest

from app.ai import translate
from app.api import ai
from app.db.dynamo import table
from tests.conftest import make_user

URL = "/api/v1/assistant/translate"
MID = "000001700000000#abcdef12"
Q, A = "How much urea for wheat?", "Give **50 kg** urea per acre [1].\n- Do not spray before rain."
HI = {Q: "गेहूँ में कितनी यूरिया डालें?", A: "प्रति एकड़ **50 किलो** यूरिया दें [1]।\n- बारिश से पहले छिड़काव न करें।",
      "When to irrigate?": "सिंचाई कब करें?"}


class Translator:
    def __init__(self, table_=HI, change=lambda s: s):
        self.t, self.change, self.prompts = table_, change, []

    def chat_messages(self, messages, tools=None):
        user = messages[1]["content"]
        self.prompts.append(user)
        parts = re.split(r"^@@(\d+)@@\n", user, flags=re.M)[1:]
        return {"content": self.change("\n".join(f"@@{n}@@\n{self.t[x.strip()]}" for n, x in zip(parts[::2], parts[1::2], strict=True)))}


@pytest.fixture
def llm(monkeypatch):
    def use(**kw):
        t = Translator(**kw)
        monkeypatch.setattr(translate, "get_llm", lambda: t)
        return t
    return use


def save(uid, **over):
    table("chat").put_item(Item={"user_id": uid, "message_id": MID, "conversation_id": "c" * 32, "question": Q, "answer": A,
                                 "grounded": True, "sources": [{"title": "Wheat", "kind": "guide"}], "steps": [],
                                 "follow_ups": ["When to irrigate?"], "expires_at": 9999999999, **over})


def ask(client, h, lang="hi", mid=MID):
    return client.post(URL, headers=h, json={"messageId": mid, "language": lang})


def test_translates_once_then_reuses_it_everywhere(client, llm):
    h, uid = make_user(client, "asha@example.com")
    save(uid)
    t = llm()
    want = {"question": HI[Q], "answer": HI[A], "followUps": ["सिंचाई कब करें?"]}
    assert ask(client, h).json() == want
    assert ask(client, h).json() == want
    assert len(t.prompts) == 1
    item = client.get("/api/v1/assistant/history", headers=h).json()["items"][0]
    assert item["id"] == MID and item["translations"] == {"hi": want}
    assert item["question"] == Q  # the original is never replaced
    assert client.get("/api/v1/assistant/conversations", headers=h).json()["items"][0]["titles"] == {"hi": HI[Q]}


@pytest.mark.parametrize("change", [
    lambda s: s.replace("50", "500"), lambda s: s.replace("[1]", ""), lambda s: s.replace(" न ", " ज़रूर "),
    lambda s: s.replace("@@1@@", ""), lambda s: "", lambda s: s + "\n@@9@@\nextra", lambda s: s.replace("50 किलो", "५ किलो")])
def test_a_translation_that_changes_a_fact_is_never_shown_or_saved(client, llm, change):
    h, uid = make_user(client, "asha@example.com")
    save(uid)
    llm(change=change)
    assert ask(client, h).status_code == 422
    assert "tr_hi" not in table("chat").get_item(Key={"user_id": uid, "message_id": MID})["Item"]


def test_hindi_digits_count_as_the_same_number(client, llm):
    h, uid = make_user(client, "asha@example.com")
    save(uid)
    llm(change=lambda s: s.replace("50 किलो", "५० किलो"))
    assert ask(client, h).status_code == 200


def test_farm_records_never_reach_the_ai_and_still_switch_language(client, llm):
    h, uid = make_user(client, "asha@example.com")
    save(uid, answer=f"**Your stock**\n- SecretSeed (x): 77 kg\n\nofficer note [2]\n\n{A}",
         sources=[{"title": "Wheat", "kind": "guide"}, {"title": "mine", "kind": "farm"}], farm_hi="**आपका भंडार**\n- SecretSeed (x): 77 किलो")
    t = llm()
    got = ask(client, h).json()["answer"]
    assert "SecretSeed" not in t.prompts[0] and "77" not in t.prompts[0] and "officer" not in t.prompts[0]
    assert got == f"**आपका भंडार**\n- SecretSeed (x): 77 किलो [2]\n\n{HI[A]}"


def test_a_records_only_answer_needs_no_ai_for_the_records(client, llm):
    h, uid = make_user(client, "asha@example.com")
    client.post("/api/v1/inventory", headers=h, json={"product_name": "Wheat", "category": "produce", "unit": "kg",
                                                      "variety": "Sharbati", "quantity": 20, "price": 25})
    r = client.post("/api/v1/assistant/ask", headers=h, json={"question": "How much is in my stock?", "language": "en"}).json()
    t = llm(table_={"How much is in my stock?": "मेरे भंडार में कितना है?", **{f: "सिंचाई कब करें?" for f in r["followUps"]}})
    got = ask(client, h, mid=r["messageId"]).json()
    assert "आपका भंडार" in got["answer"] and "Sharbati" in got["answer"]
    assert "Sharbati" not in t.prompts[0]


def test_unclear_boundary_keeps_everything_private():
    farm = [{"kind": "farm"}]
    assert translate.split_farm("records without a mark", farm) == ("records without a mark", "", "")
    assert translate.split_farm("plain", []) == ("", "", "plain")


def test_only_the_owner_can_translate_and_deleted_chats_stay_deleted(client, llm, monkeypatch):
    h, uid = make_user(client, "asha@example.com")
    other, _ = make_user(client, "other@example.com")
    save(uid)
    llm()
    assert ask(client, other).status_code == 404
    assert client.post(URL, json={"messageId": MID, "language": "hi"}).status_code == 401
    real = translate.translate

    def slow(parts, lang):
        client.delete("/api/v1/assistant/history", headers=h)
        return real(parts, lang)
    monkeypatch.setattr(ai.translate, "translate", slow)
    ask(client, h)
    assert client.get("/api/v1/assistant/history", headers=h).json()["items"] == []


def test_translation_has_its_own_daily_cap(client, llm, monkeypatch):
    from app.core.config import get_settings
    h, uid = make_user(client, "asha@example.com")
    save(uid)
    t = llm()
    monkeypatch.setattr(get_settings(), "ai_daily_translate_requests", 0)
    assert ask(client, h).status_code == 503 and t.prompts == []


def test_language_of():
    assert translate.language_of("गेहूँ में DAP और Urea डालें") == "hi"
    assert translate.language_of("Sow धान in June after rain") == "en"
    assert translate.language_of("123") == "en"
