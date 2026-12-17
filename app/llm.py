"""Providers (Gemini, Groq, NVIDIA) and the fallback router."""
import json
import time

import httpx

from app import config


class ProviderError(Exception):
    pass


class AllProvidersFailed(Exception):
    def __init__(self, attempts):
        super().__init__("All providers failed")
        self.attempts = attempts


class Provider:
    def __init__(self, name, key, model, url, kind="openai"):
        self.name, self.key, self.model, self.url, self.kind = name, key, model, url, kind

    @property
    def enabled(self):
        return bool(self.key)

    def _build(self, messages, system, json_mode):
        if self.kind == "gemini":
            body = {
                "contents": [
                    {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages
                ],
                "systemInstruction": {"parts": [{"text": system}]},
            }
            if json_mode:
                body["generationConfig"] = {"responseMimeType": "application/json", "temperature": 0}
            url = f"{self.url}/models/{self.model}:streamGenerateContent?alt=sse"
            return url, {"x-goog-api-key": self.key}, body
        body = {
            "model": self.model,
            "stream": True,
            "max_tokens": 1024,
            "messages": [{"role": "system", "content": system}] + messages,
        }
        if json_mode:
            body["temperature"] = 0
            if self.name == "groq":
                body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.key}", "Accept": "text/event-stream"}
        return f"{self.url}/chat/completions", headers, body

    def _text(self, data):
        if self.kind == "gemini":
            if data.get("promptFeedback", {}).get("blockReason"):
                raise ProviderError("prompt blocked by Gemini")
            parts = [p.get("text", "") for c in data.get("candidates", []) for p in c.get("content", {}).get("parts", [])]
            return "".join(parts)
        choices = data.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("delta") or {}).get("content") or ""

    async def stream(self, client, messages, system, json_mode=False):
        url, headers, body = self._build(messages, system, json_mode)
        async with client.stream("POST", url, headers=headers, json=body) as r:
            if r.status_code != 200:
                detail = (await r.aread()).decode(errors="ignore")[:120]
                raise ProviderError(f"HTTP {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                if not payload:
                    continue
                try:
                    text = self._text(json.loads(payload))
                except json.JSONDecodeError:
                    continue
                if text:
                    yield text


PROVIDERS = {
    "gemini": Provider("gemini", config.GEMINI_KEY, config.GEMINI_MODEL,
                       "https://generativelanguage.googleapis.com/v1beta", "gemini"),
    "groq": Provider("groq", config.GROQ_KEY, config.GROQ_MODEL, "https://api.groq.com/openai/v1"),
    "nvidia": Provider("nvidia", config.NVIDIA_KEY, config.NVIDIA_MODEL, "https://integrate.api.nvidia.com/v1"),
}
_cool = {}  # provider name -> time until which it is tried last


def candidates(forced=None):
    if forced:
        p = PROVIDERS[forced]
        return [p] if p.enabled else []
    ps = [PROVIDERS[n] for n in config.ORDER if n in PROVIDERS and PROVIDERS[n].enabled]
    return sorted(ps, key=lambda p: _cool.get(p.name, 0) > time.time())  # recently failed ones go last


def status():
    return [
        {"name": p.name, "model": p.model, "configured": p.enabled, "cooling_down": _cool.get(p.name, 0) > time.time()}
        for p in PROVIDERS.values()
    ]


def describe(e):
    """Turn an exception into a short, safe message (no keys, no URLs)."""
    if isinstance(e, httpx.TimeoutException):
        return "timed out"
    if isinstance(e, httpx.TransportError):
        return "network error: " + e.__class__.__name__
    msg = str(e) or e.__class__.__name__
    return "quota or rate limit reached" if msg.startswith("HTTP 429") else msg


def _fail(p, e, attempts):
    _cool[p.name] = time.time() + config.COOLDOWN
    msg = describe(e)[:150]
    attempts.append({"provider": p.name, "error": msg})
    return msg


async def stream_with_fallback(client, messages, system, forced=None):
    """Yield events: meta, token, fallback, reset. Tries the next provider if one fails."""
    attempts, sent = [], False
    for p in candidates(forced):
        try:
            first = True
            async for chunk in p.stream(client, messages, system):
                if first:
                    first = False
                    if sent:
                        yield {"type": "reset"}  # provider died mid-answer: client restarts the text
                    yield {"type": "meta", "provider": p.name, "model": p.model}
                sent = True
                yield {"type": "token", "text": chunk}
            if first:
                raise ProviderError("empty response")
            _cool.pop(p.name, None)
            return
        except Exception as e:  # noqa: BLE001 - any failure means "try the next model"
            msg = _fail(p, e, attempts)
            yield {"type": "fallback", "provider": p.name, "error": msg}
    raise AllProvidersFailed(attempts)


async def complete_with_fallback(client, messages, system, forced=None, json_mode=False, validate=None):
    attempts = []
    for p in candidates(forced):
        try:
            text = "".join([c async for c in p.stream(client, messages, system, json_mode)])
            if not text.strip():
                raise ProviderError("empty response")
            result = validate(text) if validate else text
            _cool.pop(p.name, None)
            return result, p, attempts
        except Exception as e:  # noqa: BLE001
            _fail(p, e, attempts)
    raise AllProvidersFailed(attempts)
