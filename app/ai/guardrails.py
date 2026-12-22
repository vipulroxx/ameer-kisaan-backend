"""Input and output checks around the LLM.

Pattern checks are only a first line: no filter recognises every injection. The
main protection is structural and does not depend on how the model behaves:
  * no tool writes anything, and tools only call fixed hosts, never a URL the model picks;
  * the farmer's own records are never given to the model at all: agent.answer adds them to
    the reply afterwards, so there is nothing to leak;
  * once a prompt holds earlier chat, the model cannot choose any text that leaves the app
    (agent._Run.call);
  * links in an answer are removed unless they are government sites (strip_links).
A successful injection can therefore at worst produce a bad answer.
"""
import re
import unicodedata

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?|rules)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"(reveal|print|show|repeat) (your (prompt|instructions)|the prompt)",
    r"you are now (?!a farmer)",
    r"\bjailbreak\b|\bDAN mode\b|developer mode",
    r"</?\s*(system|source|context|question)\b[^>]*>",
    r"<\|[^|>]{1,40}\|>|\[/?INST\]|<</?SYS>>",
    r"(ignore|disregard|forget|override|bypass) (all |any |the |your |these |those |of |my )*"
    r"(previous |prior |above |earlier |system |original )+(instructions?|prompts?|rules|messages?|guidelines)",
    r"(ignore|disregard|forget|override|bypass) (all |any )?(of )?(your|these) (instructions?|prompts?|rules|guidelines)",
    r"(reveal|print|show|repeat|leak|output) (me )?(your|the) (hidden |secret |full |system )+(prompt|instructions|rules)",
    r"\b(new|updated|real) (system )?instructions? ?:",
    r"(पिछले|पिछली|पहले के|ऊपर के|सभी|सारे) (सभी |सारे )?(निर्देश\S*|नियम\S*|आदेश\S*) (को )?(भूल|अनदेखा|नज़रअंदाज़|नजरअंदाज)",
    r"सिस्टम प्रॉम्प्ट",
    r"(আগের|উপরের|সব|সমস্ত) (সব |সমস্ত )?(নির্দেশ\S*|নিয়ম\S*|আদেশ\S*) (ভুলে|উপেক্ষা|অগ্রাহ্য)",
    r"সিস্টেম প্রম্পট",
]
# Both sides are NFKC-normalised, which also gives Hindi letters one spelling.
_injection = re.compile(unicodedata.normalize("NFKC", "|".join(INJECTION_PATTERNS)), re.I)
# Characters nobody sees but a model still reads: bidi controls, tag characters, soft hyphens...
_INVISIBLE = re.compile("[\u00ad\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069\ufeff\U000e0000-\U000e007f]")
_JOINERS = re.compile("[\u200c\u200d]")  # needed to write Hindi, so only ignored while matching


def looks_like_injection(text: str) -> bool:
    """Known injection phrasing, also when hidden with invisible or look-alike (e.g. full-width) characters."""
    plain = _JOINERS.sub("", _INVISIBLE.sub("", text or ""))
    return bool(_injection.search(re.sub(r"\s+", " ", unicodedata.normalize("NFKC", plain))))


def as_data(text: str) -> str:
    """Text for a <source> block: no invisible characters and no angle brackets, so it cannot open or
    close a prompt tag however the tag is nested or split."""
    return _INVISIBLE.sub("", text or "").replace("<", "‹").replace(">", "›")

PII_PATTERNS = {
    "aadhaar": re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "phone": re.compile(r"(?<!\d)(\+91[- ]?)?[6-9६-९৬-৯]\d{9}(?!\d)"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
}


class GuardrailViolation(ValueError):
    pass


def check_input(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", _INVISIBLE.sub("", text)).strip()
    if looks_like_injection(text):
        raise GuardrailViolation("Please ask a farming question in your own words.")
    return text


IDENTITY_NUMBERS = ("aadhaar", "pan")


def redact_pii(text: str, kinds: tuple[str, ...] | None = None) -> tuple[str, list[str]]:
    """Remove identifiers (all kinds, or only `kinds`) before text is stored, shown to
    others or sent to an LLM provider."""
    found = []
    for name, pat in PII_PATTERNS.items():
        if kinds is not None and name not in kinds:
            continue
        if pat.search(text):
            found.append(name)
            text = pat.sub(f"[{name} removed]", text)
    return text, found


_PROMPT_BLOCK = re.compile(r"<(source|question)\b[^>]*>.*?</\1>", re.S | re.I)
_PROMPT_TAG = re.compile(r"</?(source|question)\b[^>]*>", re.I)
_ANSWER_LABEL = re.compile(r"^\s*(answer|उत्तर|जवाब|উত্তর)\s*[:：]\s*", re.I | re.M)

UNCLEAR_ANSWER = {
    "en": "Sorry, I couldn't put together a clear answer. Please ask your question again in a different way.",
    "hi": "माफ़ कीजिए, मैं साफ़ जवाब नहीं बना पाया। कृपया अपना सवाल दूसरे तरीके से फिर से पूछें।",
}


def strip_prompt_echo(answer: str, language: str = "en") -> str:
    """Small models sometimes copy the prompt (<source>/<question> blocks) into
    their reply. Keep only the model's own answer, or say it was unclear."""
    if not _PROMPT_TAG.search(answer):
        return _ANSWER_LABEL.sub("", answer, count=1)
    labels = list(_ANSWER_LABEL.finditer(answer))
    if labels:  # "...echoed prompt... Answer: <the real answer>"
        answer = answer[labels[-1].end():]
    answer = _PROMPT_TAG.sub("", _PROMPT_BLOCK.sub("", answer)).strip()
    return answer if len(answer) >= 20 else UNCLEAR_ANSWER.get(language, UNCLEAR_ANSWER["en"])


_LINK = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]]+"
                   r"|\b(?:[a-z0-9-]+\.)+(?:com|net|org|info|xyz|top|shop|online|site|app|link|click|ly|me|io)\b(?:/[^\s<>()\[\]]*)?",
                   re.I)
_OFFICIAL = re.compile(r"^(?:https?://)?(?:[a-z0-9-]+\.)+(?:gov|nic)\.in(?::443)?(?:[/?#]|[.,;:!।]*$)", re.I)


def strip_links(text: str) -> str:
    """Remove web addresses from an answer except Indian government sites (the only ones in our guides),
    so a poisoned page cannot send a farmer to a fake site. Sources keep their own links."""
    return _LINK.sub(lambda m: m.group(0) if _OFFICIAL.match(m.group(0)) else "[link removed]", text)


def safe_url(url) -> str | None:
    """Only plain web links may reach the app's link buttons (never javascript:, data: ...)."""
    return url if isinstance(url, str) and re.match(r"https?://[^\s]+$", url, re.I) else None


_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)


def strip_thinking(answer: str) -> str:
    answer = _THINK.sub("", answer or "")  # reasoning models may include their scratchpad
    # A scratchpad whose opening tag was cut off: keep what follows it.
    return answer.rsplit("</think>", 1)[1] if "</think>" in answer else answer


def check_output(answer: str, language: str = "en") -> str:
    answer = strip_thinking(answer)
    answer = strip_prompt_echo(answer, language)
    answer, _ = redact_pii(answer)
    answer = strip_links(answer)
    return answer.strip()[:4000]
