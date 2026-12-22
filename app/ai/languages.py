"""The languages Kisaan AI answers in.

English and Hindi are written in the code as {"en": ..., "hi": ...}. Any other language comes from app/lang/<code>.json,
made from the reviewed sheet translations/<code>.csv by scripts/i18n/pack.js in the main repository.
To add one: a row here, its pack, and its words in SCRIPT-dependent patterns (tools, farm_context, translate).
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

Language = Literal["en", "hi", "bn"]
CODES: tuple[str, ...] = ("en", "hi", "bn")
FALLBACK = {"bn": "hi"}
# Letters only: the danda (।) belongs to every Indian script.
LETTERS = dict(en="A-Za-z", hi="\u0900-\u0963\u0966-\u097f", bn="\u0980-\u09ff")
_WORDS = {k: re.compile(f"[{v}]{{2,}}") for k, v in LETTERS.items()}
_LETTER = {k: re.compile(f"[{v}]") for k, v in LETTERS.items()}
_PACKS = Path(__file__).resolve().parent.parent / "lang"


@lru_cache
def _pack(code: str) -> dict:
    return json.loads((_PACKS / f"{code}.json").read_text(encoding="utf-8"))


def say(texts: dict, language: str):
    """One of the app's own texts (a string or a list) in this language."""
    if language in texts:
        return texts[language]
    en, spare = texts["en"], texts[FALLBACK[language]]
    if isinstance(en, list):
        return [_pack(language).get(e, h) for e, h in zip(en, spare, strict=True)]
    return _pack(language).get(en, spare)


def has_letters(text: str, language: str) -> bool:
    return bool(_LETTER[language].search(text or ""))


def words(text: str, language: str) -> int:
    return len(_WORDS[language].findall(text or ""))


def language_of(text: str) -> str:
    """The language of a text, by script. Product names in English letters are normal inside any of them."""
    text = re.sub(r"\[[^\]]*\]", " ", text or "")
    best = max((c for c in CODES if c != "en"), key=lambda c: words(text, c))
    n = words(text, best)
    return best if n and n * 2 >= words(text, "en") else "en"


def detect(question: str, requested: str) -> str:
    """Answer in the script the farmer wrote in; for English letters, in the app's language."""
    found = [c for c in CODES if c != "en" and has_letters(question, c)]
    return requested if requested in found or not found else max(found, key=lambda c: words(question, c))
