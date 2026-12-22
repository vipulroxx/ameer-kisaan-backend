"""Which of the app's scheme cards an answer is about, so the farmer can open the full details in one tap.

Keys match the Schemes screen (src/Components/ecommerce/GovernmentSchemes.js).
"""
import re

SCHEMES = {
    "farmer_id": r"farmer id|agristack|farmer registry|किसान (पहचान|आईडी|आइडी)|फ़ार्मर रजिस्ट्री|কৃষক আইডি|কৃষক রেজিস্ট্রি",
    "jrfry": r"fasal rahat|crop relief|jrfry|rajya fasal|फसल राहत|ফসল রাহত|ফসলের ত্রাণ",
    "jkrmy": r"rin mafi|loan waiver|jkrmy|ऋण माफ़ी|ऋण माफी|कर्ज़ माफ़ी|कर्ज माफी|ঋণ মাফি|ঋণ মকুব",
    "pmkisan": r"pm[- ]?kisan|kisan samman|पीएम[- ]?किसान|किसान सम्मान|পিএম[- ]?কিষাণ|কিষাণ সম্মান",
    "kcc": r"kisan credit|\bkcc\b|credit card|क्रेडिट कार्ड|ক্রেডিট কার্ড",
    "shc": r"soil health card|soil test|मृदा स्वास्थ्य|मिट्टी (की )?जाँच|মাটির স্বাস্থ্য|মাটি পরীক্ষা",
    "kusum": r"kusum|solar pump|सोलर पंप|कुसुम|সৌর পাম্প|কুসুম",
    "enam": r"e-?nam|mandi (price|bhav)|agmarknet|मंडी भाव|ई-नाम|মান্ডির দাম|ই-নাম",
}
_PATTERNS = {k: re.compile(v, re.I) for k, v in SCHEMES.items()}


def mentioned(*texts: str, limit: int = 3) -> list[str]:
    blob = " ".join(t or "" for t in texts)
    return [k for k, pat in _PATTERNS.items() if pat.search(blob)][:limit]
