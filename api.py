import os, time, uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field

import rag_core
from monitoring import cost_usd, log_request

STATE = {}

API_KEY = os.getenv("API_KEY") # if you have set an API Key, then at every req that is sent the server
# will except that API key to be passed with. ""

USE_GUARDRAILS = os.getenv("USE_GUARDRAILS", "false").lower() == "true"

@asynccontextmanager
async def lifespan(app):
    STATE["vs"] = rag_core.get_vectorstore()
    STATE["llm"] = rag_core.get_llm()
    yield

app = FastAPI(title="Kaveri Policy Assistant API", version="1.0.0", lifespan=lifespan)

def check_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Wrong or Missing API!")

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list)
    k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False

class Source(BaseModel):
    n: int
    section: str
    page: int

class AskResponse(BaseModel):
    request_id: str
    answer: str
    sources: list[Source]
    guardrail_notes: list[str]
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float

@app.get("/health")
def health():
    return {
        "status": "ok", 
        "chunks": len(STATE["vs"].get()["ids"]),
        "model": os.getenv("LLM_MODEL")
    }

@app.post("/ask", response_model=AskResponse, dependencies=[Depends(check_key)])
def ask(req: AskRequest):
    request_id, start = uuid.uuid4().hex[:12], time.perf_counter()
    history = [(t.role, t.content) for t in req.history]
    try:
        with get_usage_metadata_callback() as cb:
            if USE_GUARDRAILS:
                from guardrails import safe_answer

                text, notes, a = safe_answer(STATE["vs"], STATE["llm"], req.question, history, k = req.k, rerank=req.rerank)
            else:
                a = rag_core.answer(STATE["vs"], STATE["llm"], req.question, history, k = req.k, rerank=req.rerank)
                text, notes = a.text, []
    except Exception as e:
        log_request(request_id = request_id, status = "error", error = type(e).__name__, latency_ms = int((time.perf_counter() - start) * 1000), question_chars = len(req.question))

        raise HTTPException(status_code=502, detail="The LLM Service has Failed to respond. Try again after sometime")

    token_in = sum(u.get("input_tokens", 0) for u in cb.usage_metadata.values())
    token_out = sum(u.get("output_tokens", 0) for u in cb.usage_metadata.values())

    sources = [Source(n=n, section=a.sources[n-1].metadata["section"], page=a.sources[n-1].metadata["page"]) for n in (a.cited if a else [])]
    blocked = bool(a and not a.sources and text.startswith("Sorry, I can only help"))

    latency = int((time.perf_counter() - start) * 1000)
    cost = cost_usd(token_in, token_out)

    log_request(
        request_id = request_id, 
        status = "ok", 
        latency_ms = latency, 
        input_tokens = token_in, 
        output_tokens = token_out, 
        cost_usd = cost, 
        cited = len(sources), 
        blocked = blocked,
        k = req.k, 
        rerank = req.rerank, 
        question_chars = len(req.question)
    )

    return AskResponse(
        request_id=request_id, 
        answer=text,
        sources=sources, 
        guardrail_notes=notes, 
        latency_ms=latency, 
        input_tokens=token_in, 
        output_tokens=token_out, 
        cost_usd=cost 

    )