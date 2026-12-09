"""Which of the app's scheme cards an answer is about, so the farmer can open the full details in one tap.

Keys match the Schemes screen (src/Components/ecommerce/GovernmentSchemes.js).
"""
import re

SCHEMES = {
    "farmer_id": r"farmer id|agristack|farmer registry|किसान (पहचान|आईडी|आइडी)|फ़ार्मर रजिस्ट्री",
    "jrfry": r"fasal rahat|crop relief|jrfry|rajya fasal|फसल राहत",
    "jkrmy": r"rin mafi|loan waiver|jkrmy|ऋण माफ़ी|ऋण माफी|कर्ज़ माफ़ी|कर्ज माफी",
    "pmkisan": r"pm[- ]?kisan|kisan samman|पीएम[- ]?किसान|किसान सम्मान",
    "kcc": r"kisan credit|\bkcc\b|credit card|क्रेडिट कार्ड",
    "shc": r"soil health card|soil test|मृदा स्वास्थ्य|मिट्टी (की )?जाँच",
    "kusum": r"kusum|solar pump|सोलर पंप|कुसुम",
    "enam": r"e-?nam|mandi (price|bhav)|agmarknet|मंडी भाव|ई-नाम",
}
_PATTERNS = {k: re.compile(v, re.I) for k, v in SCHEMES.items()}


def mentioned(*texts: str, limit: int = 3) -> list[str]:
    blob = " ".join(t or "" for t in texts)
    return [k for k, pat in _PATTERNS.items() if pat.search(blob)][:limit]
