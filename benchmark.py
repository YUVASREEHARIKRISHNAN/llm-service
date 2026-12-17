"""Measure each provider and print a Markdown table. Only real measurements are reported.
Usage: python benchmark.py                       (server on :8000)
       BASE_URL=https://your-app.onrender.com python benchmark.py --write-readme
"""
import datetime
import json
import os
import pathlib
import sys
import time

import httpx

BASE = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
RUNS = 3
PROMPT = "Explain what an API is in two sentences."
TEXT = "Rahul paid 500 rupees on 3 Dec"


def chat(provider):
    t0, first = time.perf_counter(), None
    with httpx.stream("POST", f"{BASE}/chat", timeout=60,
                      json={"message": PROMPT, "provider": provider, "use_cache": False}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data:"):
                ev = json.loads(line[5:])
                if ev["type"] == "error":
                    raise RuntimeError(ev["message"])
                if ev["type"] == "token" and first is None:
                    first = time.perf_counter() - t0
    return first, time.perf_counter() - t0


def extract(provider):
    t0 = time.perf_counter()
    httpx.post(f"{BASE}/extract", timeout=60,
               json={"text": TEXT, "provider": provider, "use_cache": False}).raise_for_status()
    return time.perf_counter() - t0


def avg(xs):
    return f"{sum(xs) / len(xs):.2f}"


def main():
    httpx.get(f"{BASE}/health", timeout=120)  # wake a sleeping server first
    rows = ["| Provider | Model | Status | First word (s) | Full /chat (s) | /extract (s) | Error |",
            "|---|---|---|---|---|---|---|"]
    for p in httpx.get(f"{BASE}/status", timeout=30).json()["providers"]:
        if not p["configured"]:
            rows.append(f"| {p['name']} | {p['model']} | not configured | - | - | - | no API key set |")
            continue
        try:
            c = [chat(p["name"]) for _ in range(RUNS)]
            e = [extract(p["name"]) for _ in range(RUNS)]
            rows.append(f"| {p['name']} | {p['model']} | success | {avg([x[0] for x in c])} | "
                        f"{avg([x[1] for x in c])} | {avg(e)} | - |")
        except Exception as ex:  # noqa: BLE001
            msg = (str(ex) or ex.__class__.__name__).replace("|", "/")[:80]
            rows.append(f"| {p['name']} | {p['model']} | failure | - | - | - | {msg} |")
    stamp = f"Measured {datetime.date.today()} against `{BASE}`, average of {RUNS} runs per provider.\n\n"
    table = stamp + "\n".join(rows)
    print(table)
    if "--write-readme" in sys.argv:
        path = pathlib.Path(__file__).with_name("README.md")
        text = path.read_text()
        a, b = "<!-- BENCH:START -->", "<!-- BENCH:END -->"
        path.write_text(text[: text.index(a) + len(a)] + "\n" + table + "\n" + text[text.index(b):])
        print("\nREADME.md updated")


if __name__ == "__main__":
    main()
