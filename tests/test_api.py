import pytest

from app import llm
from tests.conftest import chat, events


def text_of(evs):
    return "".join(e["text"] for e in evs if e["type"] == "token")


# ---- startup, health, status
def test_app_starts_and_root_lists_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200 and "POST /chat" in r.json()["endpoints"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_status_lists_providers_and_cache(client):
    j = client.get("/status").json()
    assert {p["name"] for p in j["providers"]} == {"gemini", "groq", "nvidia"}
    assert all(p["configured"] for p in j["providers"]) and "hits" in j["cache"]


# ---- chat + streaming
def test_chat_streams_sse_tokens(client):
    r = chat(client)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.endswith("\n\n")
    evs = events(r)
    assert evs[0]["type"] == "meta" and evs[0]["provider"] == "gemini"
    assert sum(e["type"] == "token" for e in evs) > 1  # several chunks, not one blob
    assert text_of(evs).strip() == "Hello from gemini world"
    assert evs[-1]["type"] == "done" and evs[-1]["cached"] is False


# ---- each provider (request shape + parsing)
@pytest.mark.parametrize("name,host", [("gemini", "generativelanguage.googleapis.com"),
                                       ("groq", "api.groq.com"), ("nvidia", "integrate.api.nvidia.com")])
def test_each_provider_can_be_forced(client, upstream, name, host):
    evs = events(chat(client, provider=name))
    assert text_of(evs).strip() == f"Hello from {name} world"
    (called, req), = upstream.calls
    assert called == name and req.url.host == host
    if name == "gemini":
        assert req.headers["x-goog-api-key"] == "test-key" and "key=" not in str(req.url)
    else:
        assert req.headers["authorization"] == "Bearer test-key"


# ---- fallback
def test_fallback_gemini_to_groq_on_quota_error(client, upstream):
    upstream.behaviour["gemini"] = 429
    evs = events(chat(client))
    assert [e["provider"] for e in evs if e["type"] == "fallback"] == ["gemini"]
    assert "quota" in [e for e in evs if e["type"] == "fallback"][0]["error"]
    assert next(e for e in evs if e["type"] == "meta")["provider"] == "groq"
    assert text_of(evs).strip() == "Hello from groq world"


def test_fallback_to_nvidia_after_server_error_and_timeout(client, upstream):
    upstream.behaviour.update(gemini=500, groq="timeout")
    evs = events(chat(client))
    fb = [e for e in evs if e["type"] == "fallback"]
    assert [e["provider"] for e in fb] == ["gemini", "groq"] and fb[1]["error"] == "timed out"
    assert text_of(evs).strip() == "Hello from nvidia world"


def test_failed_provider_is_tried_last_next_time(client, upstream):
    upstream.behaviour["gemini"] = 500
    chat(client, "first question")
    upstream.calls.clear()
    chat(client, "a different question")
    assert upstream.calls[0][0] == "groq"


def test_all_providers_fail_gives_error_event(client, upstream):
    upstream.behaviour.update(gemini=500, groq=429, nvidia="timeout")
    evs = events(chat(client))
    assert evs[-1]["type"] == "error" and len(evs[-1]["attempts"]) == 3


def test_no_provider_configured_returns_503(client, monkeypatch):
    for p in llm.PROVIDERS.values():
        monkeypatch.setattr(p, "key", "")
    assert chat(client).status_code == 503
    assert client.post("/extract", json={"text": "x"}).status_code == 503


# ---- cache
def test_chat_cache_hit_skips_upstream(client, upstream):
    chat(client, "What is FastAPI?")
    n = len(upstream.calls)
    evs = events(chat(client, "  what is   FASTAPI? "))  # same question, different spacing/case
    assert len(upstream.calls) == n
    assert evs[0]["cached"] is True and evs[-1]["cached"] is True
    assert text_of(evs).strip() == "Hello from gemini world"


def test_use_cache_false_bypasses_cache(client, upstream):
    chat(client, "same")
    chat(client, "same", use_cache=False)
    assert len(upstream.calls) == 2


# ---- extract
def test_extract_returns_structured_json(client):
    r = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"})
    j = r.json()
    assert r.status_code == 200 and j["provider"] == "gemini" and j["cached"] is False
    assert j["data"] == {"name": "Rahul", "amount": 500.0, "currency": "INR", "date": "3 Dec"}


def test_extract_falls_back_when_model_returns_bad_json(client, upstream):
    upstream.behaviour["gemini"] = "badjson"
    j = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"}).json()
    assert j["provider"] == "groq" and j["fallbacks"][0]["provider"] == "gemini"


def test_extract_cached_and_failure_is_502(client, upstream):
    body = {"text": "Rahul paid 500 rupees on 3 Dec"}
    client.post("/extract", json=body)
    n = len(upstream.calls)
    assert client.post("/extract", json=body).json()["cached"] is True and len(upstream.calls) == n
    upstream.behaviour.update(gemini=500, groq=500, nvidia=500)
    r = client.post("/extract", json={"text": "another text"})
    assert r.status_code == 502 and len(r.json()["detail"]["attempts"]) == 3


# ---- invalid requests
@pytest.mark.parametrize("path,body", [
    ("/chat", {}), ("/chat", {"message": ""}), ("/chat", {"message": "x" * 4001}),
    ("/chat", {"message": "hi", "provider": "openai"}),
    ("/chat", {"message": "hi", "history": [{"role": "system", "content": "x"}]}),
    ("/extract", {}), ("/extract", {"text": ""}),
])
def test_invalid_requests_return_422(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_wrong_method_is_405(client):
    assert client.get("/chat").status_code == 405


# ---- CORS
def test_cors_allows_only_configured_origin(client):
    ok = client.get("/health", headers={"Origin": "https://app.example.vercel.app"})
    bad = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert ok.headers["access-control-allow-origin"] == "https://app.example.vercel.app"
    assert "access-control-allow-origin" not in bad.headers
