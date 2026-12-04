"""LLM and embedding providers behind one small interface.

Swap providers with LLM_PROVIDER / EMBEDDINGS_PROVIDER: "ollama" runs models
locally in docker-compose; "openai" and "azure_openai" are for cloud
deployments; "fake" is deterministic and used by the tests.
"""
import hashlib
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from functools import lru_cache
from urllib.parse import urlparse

import httpx

from app.core.config import Settings, get_settings

log = logging.getLogger(__name__)


class ProviderUnavailable(RuntimeError):
    pass


class ProviderRateLimited(ProviderUnavailable):
    """HTTP 429 from the provider; retry_after is its suggested wait in seconds."""

    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


class ToolsUnsupported(ProviderUnavailable):
    """The model or provider rejected tool calling; the caller falls back to plain RAG."""


class LLM(ABC):
    name: str

    @abstractmethod
    def chat(self, system: str, user: str) -> str: ...

    def chat_messages(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """One chat turn over a message list. Returns {"content": str|None, "tool_calls": [...]}.
        Providers without tool support raise ToolsUnsupported when tools are given."""
        if tools:
            raise ToolsUnsupported(f"{self.name} has no tool calling here")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] or "" for m in messages if m["role"] != "system")
        return {"content": self.chat(system, user), "tool_calls": []}


class Embedder(ABC):
    name: str

    @property
    def cache_id(self) -> str:
        """Identifies the vector space: cached vectors are only reused for the same id."""
        return self.name

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class DailyBudgetExhausted(ProviderUnavailable):
    """A zero-cost ceiling (Settings.ai_daily_*) is reached; resets at 00:00 UTC."""


# --- Zero-cost daily budget -------------------------------------------------
# One counter row per kind per UTC day in the sessions table (TTL-expired after two days).
# Reserving is a single conditional atomic update, so concurrent requests and multiple
# instances can never overshoot the ceiling.

def _budget_key(kind: str) -> dict:
    return {"pk": f"BUDGET#{kind}#{time.strftime('%Y-%m-%d', time.gmtime())}"}


def reserve(kind: str, max_requests: int, max_tokens: int | None = None) -> None:
    """Count one request against today's ceiling, or raise DailyBudgetExhausted."""
    from botocore.exceptions import ClientError

    from app.db.dynamo import table
    if max_requests <= 0 or (max_tokens is not None and max_tokens <= 0):
        raise DailyBudgetExhausted(f"{kind} is switched off by the zero-cost limits")
    cond = "(attribute_not_exists(n) OR n < :cap)"
    values = {":one": 1, ":cap": max_requests, ":exp": int(time.time()) + 2 * 86400}
    if max_tokens is not None:
        cond += " AND (attribute_not_exists(tokens) OR tokens < :tcap)"
        values[":tcap"] = max_tokens
    try:
        table("sessions").update_item(Key=_budget_key(kind), UpdateExpression="ADD n :one SET expires_at = :exp",
                                      ConditionExpression=cond, ExpressionAttributeValues=values)
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
            log.warning("zero-cost daily limit reached for %s; refusing provider calls until 00:00 UTC", kind)
            raise DailyBudgetExhausted(f"Today's free {kind} allowance is used up") from None
        raise


def record_tokens(kind: str, tokens: int) -> None:
    from app.db.dynamo import table
    if tokens > 0:
        table("sessions").update_item(Key=_budget_key(kind), UpdateExpression="ADD tokens :t",
                                      ExpressionAttributeValues={":t": int(tokens)})


def usage_today(kind: str) -> dict:
    from app.db.dynamo import table
    item = table("sessions").get_item(Key=_budget_key(kind), ConsistentRead=True).get("Item") or {}
    return {"requests": int(item.get("n", 0)), "tokens": int(item.get("tokens", 0))}


def _post(url: str, payload: dict, headers: dict | None = None, timeout: float = 60.0) -> dict:
    try:
        r = httpx.post(url, json=payload, headers=headers or {}, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ProviderUnavailable(f"AI provider request failed: {type(exc).__name__}") from exc
    if r.status_code == 429:
        raise ProviderRateLimited("AI provider rate limit reached", _retry_after(r))
    if r.status_code >= 400:
        # Log the provider's reason (body only: headers carry the API key). Keeps the next failure diagnosable.
        log.warning("AI provider returned %s on %s: %s", r.status_code, urlparse(url).path, r.text[:300].replace("\n", " "))
        raise ProviderUnavailable(f"AI provider returned {r.status_code}")
    return r.json()


def _retry_after(r: httpx.Response) -> float:
    """Seconds to wait, from Retry-After or Google's RetryInfo ("retryDelay": "17s")."""
    try:
        return min(float(r.headers["retry-after"]), 120.0)
    except (KeyError, ValueError):
        pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', r.text or "")
    return min(float(m.group(1)), 120.0) if m else 20.0


# --- Ollama -----------------------------------------------------------------

class OllamaLLM(LLM):
    name = "ollama"

    def __init__(self, s: Settings):
        self.s = s

    def chat(self, system: str, user: str) -> str:
        data = _post(f"{self.s.ollama_base_url}/api/chat", {
            "model": self.s.ollama_model, "stream": False, "options": {"temperature": 0.2},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }, timeout=self.s.llm_timeout_seconds)
        return data["message"]["content"]


class OllamaEmbedder(Embedder):
    name = "ollama"

    def __init__(self, s: Settings):
        self.s = s

    @property
    def cache_id(self) -> str:
        return f"ollama:{self.s.ollama_embed_model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = _post(f"{self.s.ollama_base_url}/api/embed", {"model": self.s.ollama_embed_model, "input": texts},
                     timeout=self.s.llm_timeout_seconds)
        return data["embeddings"]


# --- OpenAI / Azure OpenAI --------------------------------------------------

class OpenAILLM(LLM):
    name = "openai"

    def __init__(self, s: Settings, azure: bool = False):
        self.s, self.azure = s, azure
        if azure and not (s.azure_openai_endpoint and s.azure_openai_api_key and s.azure_openai_chat_deployment):
            raise ProviderUnavailable("Azure OpenAI is not configured")
        if not azure and not s.openai_api_key:
            raise ProviderUnavailable("OpenAI is not configured")

    def chat(self, system: str, user: str) -> str:
        reserve("chat", self.s.ai_daily_chat_requests, self.s.ai_daily_chat_tokens)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.azure:
            url = (f"{self.s.azure_openai_endpoint.rstrip('/')}/openai/deployments/"
                   f"{self.s.azure_openai_chat_deployment}/chat/completions?api-version={self.s.azure_openai_api_version}")
            data = _post(url, {"messages": msgs, "temperature": 0.2}, {"api-key": self.s.azure_openai_api_key},
                         self.s.llm_timeout_seconds)
        else:
            data = _post(f"{self.s.openai_base_url}/chat/completions",
                         {"model": self.s.openai_model, "messages": msgs, "temperature": 0.2},
                         {"Authorization": f"Bearer {self.s.openai_api_key}"}, self.s.llm_timeout_seconds)
        answer = data["choices"][0]["message"]["content"]
        # Providers report usage; if one does not, assume ~3 characters per token.
        used = (data.get("usage") or {}).get("total_tokens") or (len(system) + len(user) + len(answer or "")) // 3
        record_tokens("chat", used)
        return answer

    def _send(self, url: str, payload: dict, headers: dict) -> httpx.Response:
        try:
            return httpx.post(url, json=payload, headers=headers, timeout=self.s.llm_timeout_seconds)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(f"AI provider request failed: {type(exc).__name__}") from exc

    def chat_messages(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        reserve("chat", self.s.ai_daily_chat_requests, self.s.ai_daily_chat_tokens)
        payload: dict = {"messages": messages, "temperature": 0.2}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if self.azure:
            url = (f"{self.s.azure_openai_endpoint.rstrip('/')}/openai/deployments/"
                   f"{self.s.azure_openai_chat_deployment}/chat/completions?api-version={self.s.azure_openai_api_version}")
            headers = {"api-key": self.s.azure_openai_api_key}
        else:
            url, headers = f"{self.s.openai_base_url}/chat/completions", {"Authorization": f"Bearer {self.s.openai_api_key}"}
            payload["model"] = self.s.openai_model
            # Groq refuses tool calls from reasoning models unless this is "parsed" or "hidden".
            fmt = self.s.llm_reasoning_format or ("hidden" if "api.groq.com" in self.s.openai_base_url else None)
            if fmt and fmt != "none":
                payload["reasoning_format"] = fmt
        r = self._send(url, payload, headers)
        if r.status_code == 400 and "reasoning_format" in payload and "reasoning" in r.text.lower():
            # This model does not take the parameter: retry once without it.
            payload.pop("reasoning_format")
            r = self._send(url, payload, headers)
        if r.status_code == 429:
            raise ProviderRateLimited("AI provider rate limit reached", _retry_after(r))
        if r.status_code >= 400:
            # Provider error text helps diagnose from the logs; it never contains our key.
            log.warning("AI provider returned %s: %s", r.status_code, r.text[:300].replace("\n", " "))
        if r.status_code == 400 and tools:
            # e.g. "tool_use_failed" or a model without function calling
            raise ToolsUnsupported("provider rejected the tool call request")
        if r.status_code >= 400:
            raise ProviderUnavailable(f"AI provider returned {r.status_code}")
        data = r.json()
        msg = data["choices"][0]["message"]
        text = sum(len(m.get("content") or "") for m in messages)
        record_tokens("chat", (data.get("usage") or {}).get("total_tokens") or text // 3)
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "arguments": c["function"].get("arguments") or "{}"} for i, c in enumerate(msg.get("tool_calls") or [])]
        return {"content": msg.get("content"), "tool_calls": calls}


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(self, s: Settings, azure: bool = False):
        self.s, self.azure = s, azure
        if azure and not (s.azure_openai_endpoint and s.azure_openai_api_key and s.azure_openai_embed_deployment):
            raise ProviderUnavailable("Azure OpenAI embeddings are not configured")
        self.base_url = (s.openai_embed_base_url or s.openai_base_url).rstrip("/")
        self._cache_id = (f"azure:{s.azure_openai_endpoint}:{s.azure_openai_embed_deployment}" if azure
                          else f"openai:{self.base_url}:{s.openai_embed_model}")
        self.api_key = s.openai_embed_api_key or s.openai_api_key
        if not azure and not self.api_key:
            raise ProviderUnavailable("OpenAI is not configured")

    @property
    def cache_id(self) -> str:
        return self._cache_id

    def embed(self, texts: list[str]) -> list[list[float]]:
        reserve("embed", self.s.ai_daily_embed_requests)
        if self.azure:
            url = (f"{self.s.azure_openai_endpoint.rstrip('/')}/openai/deployments/"
                   f"{self.s.azure_openai_embed_deployment}/embeddings?api-version={self.s.azure_openai_api_version}")
            data = _post(url, {"input": texts}, {"api-key": self.s.azure_openai_api_key}, self.s.llm_timeout_seconds)
        else:
            data = _post(f"{self.base_url}/embeddings", {"model": self.s.openai_embed_model, "input": texts},
                         {"Authorization": f"Bearer {self.api_key}"}, self.s.llm_timeout_seconds)
        # OpenAI returns an "index" per item; some compatible APIs (Gemini) omit it and keep input order.
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]


# --- Fake (tests / offline) -------------------------------------------------

class FakeEmbedder(Embedder):
    """Hashed bag-of-words vectors: deterministic, offline, good enough for tests."""
    name = "fake"
    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z]{3,}", t.lower()):
                v[int(hashlib.md5(w.encode(), usedforsecurity=False).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FakeLLM(LLM):
    """Deterministic stand-in. As an agent it asks for the weather when the question mentions it,
    searches the web when the guides had nothing, then answers from source [1]."""
    name = "fake"

    def chat(self, system: str, user: str) -> str:
        first = re.search(r"<source id=\"1\"[^>]*>\s*(.+?)\s*</source>", user, re.S)
        return f"Based on the guides [1]: {first.group(1)[:200]}" if first else "I don't know based on the available guides."

    def chat_messages(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        import json
        convo = "\n".join(m.get("content") or "" for m in messages if m["role"] != "system")
        used_tools = any(m["role"] == "tool" for m in messages)
        if tools and not used_tools:
            question = re.search(r"<question>\s*(.+?)\s*</question>", convo, re.S)
            q = question.group(1) if question else convo[-200:]
            district = re.search(r"weather.*?\bin ([A-Z][a-z]+)", q)
            if district:
                return {"content": None, "tool_calls": [
                    {"id": "c1", "name": "get_weather", "arguments": json.dumps({"district": district.group(1)})}]}
            if "<source" not in convo:
                return {"content": None, "tool_calls": [
                    {"id": "c1", "name": "search_web", "arguments": json.dumps({"query": q[:80]})}]}
        first = re.search(r"<source id=\"(\d+)\"[^>]*>\s*(.+?)\s*</source>", convo, re.S)
        content = (f"Based on the sources [{first.group(1)}]: {first.group(2)[:200]}" if first
                   else "I don't know based on the available guides.")
        return {"content": content, "tool_calls": []}


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    return {"ollama": lambda: OllamaLLM(s), "openai": lambda: OpenAILLM(s),
            "azure_openai": lambda: OpenAILLM(s, azure=True), "fake": FakeLLM}[s.llm_provider]()


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return {"ollama": lambda: OllamaEmbedder(s), "openai": lambda: OpenAIEmbedder(s),
            "azure_openai": lambda: OpenAIEmbedder(s, azure=True), "fake": FakeEmbedder}[s.embeddings_provider]()
