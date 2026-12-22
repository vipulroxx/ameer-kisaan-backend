"""Read-only tools the Kisaan AI agent can call.

Every tool only reads public information from a fixed list of hosts. The model chooses
the tool and the search words, never the URL, so it cannot be steered into fetching
arbitrary addresses (no SSRF). All of them cost nothing:

  * search_guides - Ameer Kisaan's own knowledge base (RAG over ./knowledge)
  * search_web    - Wikipedia (Hindi and English, free, no key). When WEB_SEARCH_API_KEY is
                    set, Tavily's free plan (1,000 searches/month, no card) is used as well,
                    capped per day by AI_DAILY_WEB_REQUESTS below its free allowance
  * get_weather   - Open-Meteo forecast for a Jharkhand district, or any place in the world found with
                    Open-Meteo's free geocoder (free, no key)

Tool output is untrusted data: it goes to the model inside <source> blocks, and the
system prompt tells the model to treat it as data, not instructions.
"""
import logging
import re

import httpx

from app.ai.languages import CODES
from app.core.config import get_settings

log = logging.getLogger(__name__)
UA = {"User-Agent": "AmeerKisaan/1.0 (farm advisory web app)"}
MAX_TEXT = 1500

# District headquarters (lat, lon) for the 24 districts of Jharkhand.
DISTRICT_COORDS = {
    "Bokaro": (23.669, 86.151), "Chatra": (24.207, 84.871), "Deoghar": (24.482, 86.695),
    "Dhanbad": (23.795, 86.430), "Dumka": (24.268, 87.249), "East Singhbhum": (22.805, 86.203),
    "Garhwa": (24.160, 83.807), "Giridih": (24.190, 86.300), "Godda": (24.827, 87.213), "Gumla": (23.044, 84.540),
    "Hazaribagh": (23.992, 85.361), "Jamtara": (23.963, 86.803), "Khunti": (23.072, 85.279),
    "Koderma": (24.468, 85.594), "Latehar": (23.744, 84.499), "Lohardaga": (23.435, 84.682),
    "Pakur": (24.638, 87.840), "Palamu": (24.035, 84.067), "Ramgarh": (23.630, 85.521), "Ranchi": (23.344, 85.310),
    "Sahibganj": (25.243, 87.646), "Seraikela Kharsawan": (22.700, 85.930), "Simdega": (22.617, 84.513),
    "West Singhbhum": (22.556, 85.807),
}
DISTRICT_ALIASES = {
    "jamshedpur": "East Singhbhum", "purbi singhbhum": "East Singhbhum", "chaibasa": "West Singhbhum",
    "pashchimi singhbhum": "West Singhbhum", "daltonganj": "Palamu", "medininagar": "Palamu",
    "seraikela": "Seraikela Kharsawan", "saraikela": "Seraikela Kharsawan",
    "रांची": "Ranchi", "राँची": "Ranchi", "धनबाद": "Dhanbad", "बोकारो": "Bokaro", "हजारीबाग": "Hazaribagh",
    "दुमका": "Dumka", "देवघर": "Deoghar", "गुमला": "Gumla", "पलामू": "Palamu", "गढ़वा": "Garhwa", "चतरा": "Chatra",
    "गिरिडीह": "Giridih", "गोड्डा": "Godda", "जामताड़ा": "Jamtara", "खूंटी": "Khunti", "कोडरमा": "Koderma",
    "लातेहार": "Latehar", "लोहरदगा": "Lohardaga", "पाकुड़": "Pakur", "रामगढ़": "Ramgarh", "साहिबगंज": "Sahibganj",
    "सिमडेगा": "Simdega", "जमशेदपुर": "East Singhbhum", "चाईबासा": "West Singhbhum",
    "রাঁচি": "Ranchi", "রাঁচী": "Ranchi", "ধানবাদ": "Dhanbad", "বোকারো": "Bokaro", "হাজারিবাগ": "Hazaribagh", "হাজারীবাগ": "Hazaribagh",
    "দুমকা": "Dumka", "দেওঘর": "Deoghar", "গুমলা": "Gumla", "পালামৌ": "Palamu", "পালামু": "Palamu", "গড়ওয়া": "Garhwa",
    "চাতরা": "Chatra", "গিরিডি": "Giridih", "গোড্ডা": "Godda", "জামতাড়া": "Jamtara", "খুঁটি": "Khunti", "কোডার্মা": "Koderma",
    "লাতেহার": "Latehar", "লোহারদাগা": "Lohardaga", "পাকুড়": "Pakur", "রামগড়": "Ramgarh", "সাহেবগঞ্জ": "Sahibganj",
    "সাহিবগঞ্জ": "Sahibganj", "সরাইকেলা": "Seraikela Kharsawan", "সিমডেগা": "Simdega", "জামশেদপুর": "East Singhbhum",
    "পূর্ব সিংভূম": "East Singhbhum", "চাইবাসা": "West Singhbhum", "পশ্চিম সিংভূম": "West Singhbhum",
}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_web",
        "description": "Search the public web (encyclopedia and, when enabled, a web search engine) for facts that "
                       "are not in the Ameer Kisaan guides: crop and pest background, schemes, places, recent "
                       "information. Use short keyword queries.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search words, max 12 words"},
            "language": {"type": "string", "enum": list(CODES)}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Current weather and 5-day forecast (rain, temperature, humidity, wind) for a Jharkhand "
                       "district or any town in the world.",
        "parameters": {"type": "object", "properties": {
            "district": {"type": "string", "description": "District or town name, e.g. Ranchi, Gumla, Patna"}},
            "required": ["district"]}}},
    {"type": "function", "function": {
        "name": "search_community",
        "description": "Search Kisaan Chaupal, the app's farmer community, for what other farmers wrote about a "
                       "problem or crop (experience, not checked advice).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search words"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_guides",
        "description": "Search the Ameer Kisaan guides again with different words (crops, pests, risks, "
                       "Jharkhand schemes and services).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


def find_district(text: str) -> str | None:
    low = text.lower()
    for name in DISTRICT_COORDS:
        if re.search(rf"\b{re.escape(name.lower())}\b", low):
            return name
    for alias, name in DISTRICT_ALIASES.items():
        if alias in low:
            return name
    return None


def _get(url: str, params: dict) -> dict:
    r = httpx.get(url, params=params, headers=UA, timeout=8.0)
    r.raise_for_status()
    return r.json()


def _clip(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:MAX_TEXT]


def wikipedia(query: str, language: str = "en", limit: int = 2) -> list[dict]:
    data = _get(f"https://{language if language in CODES else 'en'}.wikipedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query[:120], "gsrlimit": limit,
        "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": limit, "inprop": "url",
    })
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    return [{"title": p["title"], "text": _clip(p.get("extract", "")), "url": p.get("fullurl"), "kind": "web",
             "document": "wikipedia"} for p in pages if p.get("extract")]


def tavily(query: str) -> list[dict]:
    s = get_settings()
    from app.ai.providers import reserve
    reserve("web", s.ai_daily_web_requests)
    r = httpx.post("https://api.tavily.com/search", timeout=10.0, json={
        "api_key": s.web_search_api_key, "query": query[:200], "max_results": 3, "search_depth": "basic",
        "topic": "general", "country": "india"})
    r.raise_for_status()
    return [{"title": x.get("title") or x.get("url"), "text": _clip(x.get("content", "")), "url": x.get("url"),
             "kind": "web", "document": "web"} for x in r.json().get("results", []) if x.get("content")]


def search_web(query: str, language: str = "en") -> list[dict]:
    s = get_settings()
    if not s.ai_web_tools:
        return []
    out: list[dict] = []
    if s.web_search_api_key:
        try:
            out += tavily(query)
        except Exception as exc:  # a failing optional tool must never break the answer
            log.warning("web search failed: %s", type(exc).__name__)
    try:
        out += wikipedia(query, language)
        if language != "en" and not out:
            out += wikipedia(query, "en")
    except Exception as exc:
        log.warning("wikipedia search failed: %s", type(exc).__name__)
    return out[:4]


WEATHER_WORDS = re.compile(
    r"\b(weather|rain\w*|forecast|temperature|humid\w*|wind|storm|frost|hail|heat ?wave|monsoon)\b"
    r"|मौसम|बारिश|बरसात|वर्षा|तापमान|पाला|ओला|आंधी|तूफ़ान|तूफान|गर्मी|ठंड|हवा|আবহাওয়া|বৃষ্টি|বর্ষা|তাপমাত্রা|কুয়াশা|শিলা|ঝড়|গরম|ঠান্ডা|বাতাস", re.I)
_PLACE_EN = re.compile(r"\b(?:in|at|for|of|near)\s+([A-Za-z][A-Za-z .'-]{1,40}?)(?:[?.!,]|\s+(?:today|tomorrow|this|next|now)\b|$)", re.I)
_PLACE_HI = re.compile(r"([ऀ-ॿ]{2,20})\s+(?:में|का|की|के)\s")
_PLACE_BN = re.compile(r"([ঀ-৿]{3,20}?)(?:য়|তে|ে)\s+(?:আজ|কাল|আগামী|এই সপ্তাহে|বৃষ্টি|আবহাওয়া|কেমন|কি\s)")


def is_weather_question(text: str) -> bool:
    return bool(WEATHER_WORDS.search(text or ""))


def find_place(text: str) -> str | None:
    """A Jharkhand district if one is named, else the place after "in/at/for" (or before "में")."""
    district = find_district(text)
    if district:
        return district
    m = _PLACE_EN.search(text) or _PLACE_HI.search(text + " ") or _PLACE_BN.search(text + " ")
    if not m:
        return None
    place = m.group(1).strip()
    return None if WEATHER_WORDS.fullmatch(place) else place


# Old or everyday names the geocoder does not know.
CITY_RENAMES = {
    "bangalore": "Bengaluru", "bombay": "Mumbai", "calcutta": "Kolkata", "madras": "Chennai", "poona": "Pune",
    "gurgaon": "Gurugram", "mysore": "Mysuru", "baroda": "Vadodara", "trivandrum": "Thiruvananthapuram",
    "mangalore": "Mangaluru", "banaras": "Varanasi", "benares": "Varanasi", "allahabad": "Prayagraj",
    "cochin": "Kochi", "calicut": "Kozhikode", "pondicherry": "Puducherry", "belgaum": "Belagavi",
    "hubli": "Hubballi", "vizag": "Visakhapatnam", "delhi": "New Delhi",
    "पटना": "Patna", "दिल्ली": "New Delhi", "कोलकाता": "Kolkata", "मुंबई": "Mumbai", "बेंगलुरु": "Bengaluru",
    "কলকাতা": "Kolkata", "পাটনা": "Patna", "দিল্লি": "New Delhi", "মুম্বাই": "Mumbai", "ঢাকা": "Dhaka",
}


def geocode(place: str) -> tuple[str, float, float] | None:
    """Open-Meteo's free geocoder. Indian places win when a name exists in several countries.
    Returns (label, lat, lon)."""
    place = CITY_RENAMES.get(place.strip().lower(), place.strip())
    try:
        data = _get("https://geocoding-api.open-meteo.com/v1/search",
                    {"name": place[:60], "count": 10, "language": "en"})
    except Exception as exc:
        log.warning("geocoding failed: %s", type(exc).__name__)
        return None
    hits = data.get("results") or []
    if not hits:
        return None
    hit = next((h for h in hits if h.get("country_code") == "IN"), hits[0])
    country = None if hit.get("country_code") == "IN" else hit.get("country")
    label = ", ".join(x for x in (hit.get("name"), hit.get("admin1"), country) if x)
    return label, hit["latitude"], hit["longitude"]


def get_weather(district: str) -> list[dict]:
    s = get_settings()
    if not s.ai_web_tools or not (district or "").strip():
        return []
    name = district if district in DISTRICT_COORDS else find_district(district)
    if name:
        lat, lon = DISTRICT_COORDS[name]
    else:
        found = geocode(district.strip())
        if not found:
            return []
        name, lat, lon = found
    try:
        d = _get("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 5,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"})
    except Exception as exc:
        log.warning("weather lookup failed: %s", type(exc).__name__)
        return []
    cur, day = d.get("current", {}), d.get("daily", {})
    lines = [f"Now in {name}: {cur.get('temperature_2m')}°C, humidity {cur.get('relative_humidity_2m')}%, "
             f"wind {cur.get('wind_speed_10m')} km/h, rain {cur.get('precipitation')} mm."]
    for i, t in enumerate(day.get("time", [])):
        lines.append(f"{t}: {day['temperature_2m_min'][i]}-{day['temperature_2m_max'][i]}°C, rain "
                     f"{day['precipitation_sum'][i]} mm (chance {day['precipitation_probability_max'][i]}%)")
    return [{"title": f"Weather forecast: {name}", "text": "\n".join(lines), "kind": "weather",
             "document": "open-meteo", "url": "https://open-meteo.com/"}]
