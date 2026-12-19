
import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import config, llm
from app.cache import TTLCache, make_key
from app.rag.retriever import retrieve_relevant_chunks


# --------------------------------------------------
# SYSTEM PROMPTS
# --------------------------------------------------

CHAT_SYSTEM = "You are a helpful assistant. Answer clearly and concisely."

EXTRACT_SYSTEM = (
    "You extract structured data from messy text. Reply with ONLY a JSON object with exactly these keys: "
    "name (string or null, the person's name), amount (number or null, digits only), "
    "currency (ISO code such as INR, or null; rupees means INR), "
    "date (string or null; ISO YYYY-MM-DD if the year is stated, otherwise the date as written, e.g. '3 Dec'). "
    "Use null for anything missing. No explanation, no markdown."
)

ANSWER_SYSTEM = """
You are a document question-answering assistant.

Answer the user's question using ONLY the supplied document context.

Rules:
1. Do not use outside knowledge.
2. If the answer is not supported by the context, respond exactly:
   I don't know based on the provided document.
3. Cite supporting information using the format [Page N].
4. Only cite page numbers that appear in the supplied context.
5. Do not invent facts or citations.
6. Give a clear and concise answer.
"""

ProviderName = Literal["gemini", "groq", "nvidia"]


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(30, connect=10)
    )
    yield
    await app.state.client.aclose()


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="LLM Service",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

cache = TTLCache(config.CACHE_TTL, config.CACHE_MAX)


# --------------------------------------------------
# REQUEST AND RESPONSE MODELS
# --------------------------------------------------

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(
        default_factory=list,
        max_length=20
    )
    provider: Optional[ProviderName] = None
    use_cache: bool = True


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    provider: Optional[ProviderName] = None
    use_cache: bool = True


class Extracted(BaseModel):
    name: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    date: Optional[str] = None


class ExtractResponse(BaseModel):
    data: Extracted
    provider: str
    model: str
    cached: bool
    latency_ms: int
    fallbacks: list[dict] = Field(default_factory=list)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    provider: Optional[ProviderName] = None


class AnswerResponse(BaseModel):
    answer: str
    citations: list[int]
    provider: str
    model: str
    latency_ms: int
    fallbacks: list[dict] = Field(default_factory=list)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def sse(event):
    return f"data: {json.dumps(event)}\n\n"


def ms(t0):
    return int((time.perf_counter() - t0) * 1000)


def parse_extraction(text):
    text = re.sub(
        r"^```(?:json)?|```$",
        "",
        text.strip(),
        flags=re.M
    ).strip()

    data = json.loads(
        text[text.find("{"):text.rfind("}") + 1]
    )

    return Extracted.model_validate(data)


# --------------------------------------------------
# ROOT AND STATUS ENDPOINTS
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "LLM Service",
        "endpoints": [
            "POST /chat",
            "POST /extract",
            "POST /answer",
            "GET /health",
            "GET /status"
        ]
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    return {
        "providers": llm.status(),
        "cache": cache.stats()
    }


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post("/chat")
async def chat(req: ChatRequest):

    if not llm.candidates(req.provider):
        raise HTTPException(
            status_code=503,
            detail="No LLM provider is configured. Add API keys in the environment."
        )

    messages = (
        [m.model_dump() for m in req.history]
        + [{"role": "user", "content": req.message.strip()}]
    )

    key = make_key("chat", req.provider, messages)

    hit = cache.get(key) if req.use_cache else None

    client = app.state.client

    async def events():

        t0 = time.perf_counter()

        if hit:
            yield sse({
                "type": "meta",
                "provider": hit["provider"],
                "model": hit["model"],
                "cached": True
            })

            for piece in re.findall(
                r"\S+\s*|\s+",
                hit["text"]
            ):
                yield sse({
                    "type": "token",
                    "text": piece
                })

            yield sse({
                "type": "done",
                "cached": True,
                "provider": hit["provider"],
                "latency_ms": ms(t0)
            })

            return

        parts = []
        meta = {}
        first_ms = None

        try:
            async for ev in llm.stream_with_fallback(
                client,
                messages,
                CHAT_SYSTEM,
                req.provider
            ):

                if ev["type"] == "token":
                    first_ms = first_ms or ms(t0)
                    parts.append(ev["text"])

                elif ev["type"] == "reset":
                    parts.clear()

                elif ev["type"] == "meta":
                    meta = ev

                yield sse(ev)

        except llm.AllProvidersFailed as e:
            yield sse({
                "type": "error",
                "message": "All AI providers failed. Try again in a minute.",
                "attempts": e.attempts
            })
            return

        except Exception as e:
            yield sse({
                "type": "error",
                "message": f"Unexpected error: {e.__class__.__name__}"
            })
            return

        text = "".join(parts)

        if text.strip() and meta.get("provider"):
            cache.set(
                key,
                {
                    "text": text,
                    "provider": meta["provider"],
                    "model": meta["model"]
                }
            )

        yield sse({
            "type": "done",
            "cached": False,
            "provider": meta.get("provider"),
            "first_token_ms": first_ms,
            "latency_ms": ms(t0)
        })

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# --------------------------------------------------
# EXTRACT ENDPOINT
# --------------------------------------------------

@app.post("/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):

    if not llm.candidates(req.provider):
        raise HTTPException(
            status_code=503,
            detail="No LLM provider is configured. Add API keys in the environment."
        )

    t0 = time.perf_counter()

    key = make_key(
        "extract",
        req.provider,
        req.text.strip()
    )

    hit = cache.get(key) if req.use_cache else None

    if hit:
        return ExtractResponse(
            **hit,
            cached=True,
            latency_ms=ms(t0),
            fallbacks=[]
        )

    try:
        data, p, attempts = await llm.complete_with_fallback(
            app.state.client,
            [
                {
                    "role": "user",
                    "content": req.text.strip()
                }
            ],
            EXTRACT_SYSTEM,
            forced=req.provider,
            json_mode=True,
            validate=parse_extraction
        )

    except llm.AllProvidersFailed as e:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "All AI providers failed.",
                "attempts": e.attempts
            }
        )

    saved = {
        "data": data.model_dump(),
        "provider": p.name,
        "model": p.model
    }

    if req.use_cache:
        cache.set(key, saved)

    return ExtractResponse(
        **saved,
        cached=False,
        latency_ms=ms(t0),
        fallbacks=attempts
    )


# --------------------------------------------------
# RAG ANSWER ENDPOINT
# --------------------------------------------------


@app.post("/answer", response_model=AnswerResponse)
async def answer(req: AnswerRequest):
    t0 = time.perf_counter()
    question = req.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    if not llm.candidates(req.provider):
        raise HTTPException(
            status_code=503,
            detail="No LLM provider is configured."
        )

    try:
        # Retrieve 20 candidates and rerank to the best 5.
        chunks = await asyncio.to_thread(
            retrieve_relevant_chunks,
            question,
            "data/processed",
            20,
            5
        )

        if not chunks:
            return AnswerResponse(
                answer="I don't know based on the provided document.",
                citations=[],
                provider="",
                model="",
                latency_ms=ms(t0),
                fallbacks=[]
            )

        # Prepare document context with page numbers.
        context = "\n\n".join(
            f"[Page {chunk['page']}]\n{chunk['text']}"
            for chunk in chunks
        )

        messages = [
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        result, provider, attempts = await llm.complete_with_fallback(
            app.state.client,
            messages,
            ANSWER_SYSTEM,
            forced=req.provider,
            json_mode=False
        )

        # Only accept citations from retrieved pages.
        available_pages = {
            int(chunk["page"]) for chunk in chunks
        }

        cited_pages = sorted({
            int(page)
            for page in re.findall(
                r"\[?\s*(?:Page|page)\s*(\d+)\s*\]?",
                result
            )
            if int(page) in available_pages
        })

        # Preserve a valid answer and append its citations
        # if the model did not include a valid page citation.
        if "I don't know based on the provided document." in result:
            result = "I don't know based on the provided document."
            cited_pages = []
        elif not cited_pages:
            cited_pages = sorted(available_pages)
            result = (
                result.strip()
                + "\n\nSource: "
                + ", ".join(f"[Page {p}]" for p in cited_pages)
            )

        return AnswerResponse(
            answer=result,
            citations=cited_pages,
            provider=provider.name,
            model=provider.model,
            latency_ms=ms(t0),
            fallbacks=attempts
        )

    except llm.AllProvidersFailed as e:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "All configured providers failed.",
                "attempts": e.attempts
            }
        )

    except HTTPException:
        raise

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Document index not found. Please index the PDF first."
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Document answering failed. Check the server logs."
        )
