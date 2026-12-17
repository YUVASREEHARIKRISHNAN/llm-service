import json
import os

# Fake keys + one allowed origin, set BEFORE the app is imported.
for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "NVIDIA_API_KEY"):
    os.environ[k] = "test-key"
os.environ["ALLOWED_ORIGINS"] = "https://app.example.vercel.app"

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import llm  # noqa: E402
from app.main import app, cache  # noqa: E402

EXTRACT_JSON = '{"name": "Rahul", "amount": 500, "currency": "INR", "date": "3 Dec"}'


class FakeUpstream:
    """Stands in for Gemini, Groq and NVIDIA (automated tests only).
    behaviour[name] = "ok" | "badjson" | "timeout" | an HTTP status code (e.g. 429)."""

    def __init__(self):
        self.behaviour, self.calls = {}, []

    def __call__(self, request):
        host = request.url.host
        name = "gemini" if "generativelanguage" in host else "groq" if "groq" in host else "nvidia"
        self.calls.append((name, request))
        mode = self.behaviour.get(name, "ok")
        if mode == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if isinstance(mode, int):
            return httpx.Response(mode, json={"error": "upstream failure"})
        if "extract structured data" in request.content.decode():
            text = "this is not json" if mode == "badjson" else EXTRACT_JSON
        else:
            text = f"Hello from {name} world"
        chunks = [w + " " for w in text.split(" ")]
        if name == "gemini":
            frames = [{"candidates": [{"content": {"parts": [{"text": c}]}}]} for c in chunks]
            body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames)
        else:
            frames = [{"choices": [{"delta": {"content": c}}]} for c in chunks]
            body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def upstream():
    return FakeUpstream()


@pytest.fixture
def client(upstream):
    llm._cool.clear()
    cache.d.clear()
    cache.hits = cache.misses = 0
    with TestClient(app) as c:  # runs startup/shutdown
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        yield c


def events(resp):
    return [json.loads(line[5:]) for line in resp.text.splitlines() if line.startswith("data:")]


def chat(client, message="Hi there", **extra):
    return client.post("/chat", json={"message": message, **extra})
