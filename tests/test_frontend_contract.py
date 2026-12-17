"""Static checks that the web page matches the backend. This is NOT a browser test."""
import pathlib
import re

FRONT = pathlib.Path(__file__).resolve().parent.parent / "frontend"
HTML = (FRONT / "public" / "index.html").read_text()


def test_page_calls_backend_endpoints_and_reads_sse_frames():
    assert 'post("/chat"' in HTML and 'post("/extract"' in HTML
    for event_type in ("token", "reset", "fallback", "error", "done"):
        assert f'"{event_type}"' in HTML
    assert "Waking up the server" in HTML


def test_backend_url_comes_from_environment_not_hardcoded():
    assert "APP_CONFIG" in HTML and "API_URL" in (FRONT / "build.js").read_text()
    assert not re.search(r"https?://[\w.-]+\.onrender\.com", HTML)


def test_no_api_keys_or_provider_urls_in_frontend():
    for f in FRONT.rglob("*"):
        if f.is_file():
            text = f.read_text(errors="ignore")
            assert not re.search(r"AIza[\w-]{20,}|gsk_[\w]{20,}|nvapi-[\w-]{20,}", text), f
            assert "api.groq.com" not in text and "generativelanguage" not in text
