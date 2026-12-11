"""Small OpenAI-like serving contract with safe defaults and telemetry."""
import json
import os
import secrets
import time
from collections.abc import Iterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from .serving import EchoBackend, MetricsStore, MiniGPTBackend, MistralQLoRABackend, collect
from .safety import REFUSAL, assess_prompt

app = FastAPI(title="LLM Training Adaptation and Inference API", version="0.1.2")
metrics = MetricsStore()
backends = {"mini-gpt": EchoBackend(), "mistral-7b": EchoBackend()}
_recent_requests: list[float] = []


def configure_minigpt_from_environment() -> None:
    """Enable a real Mini-GPT backend only when both explicit paths are supplied."""
    root = os.getenv("MINI_GPT_ROOT")
    checkpoint = os.getenv("MINI_GPT_CHECKPOINT")
    if root and checkpoint:
        backends["mini-gpt"] = MiniGPTBackend(Path(root), Path(checkpoint))


def configure_mistral_from_environment() -> None:
    root = os.getenv("QLORA_ROOT")
    config = os.getenv("QLORA_CONFIG")
    adapter = os.getenv("QLORA_ADAPTER")
    if root and config:
        backends["mistral-7b"] = MistralQLoRABackend(Path(root), Path(config), Path(adapter) if adapter else None)


from pathlib import Path
configure_minigpt_from_environment()
configure_mistral_from_environment()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=16_384)
    model: str = Field(pattern="^(mini-gpt|mistral-7b)$")
    adapter: str | None = None
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.7, gt=0, le=2)
    stream: bool = False


def _backend_label(backend: object) -> str:
    return "mock_only" if isinstance(backend, EchoBackend) else "local_model"


@app.middleware("http")
async def request_controls(request: Request, call_next):
    """Small in-process safety controls; a reverse proxy owns distributed limits."""
    trace_id = request.headers.get("X-Trace-Id") or secrets.token_hex(12)
    required_key = os.getenv("LLM_API_KEY")
    if required_key and request.url.path.startswith("/v1/"):
        supplied = request.headers.get("X-API-Key")
        if not supplied or not secrets.compare_digest(supplied, required_key):
            return JSONResponse({"detail": "Unauthorized", "trace_id": trace_id}, status_code=401)
    now = time.monotonic()
    _recent_requests[:] = [stamp for stamp in _recent_requests if now - stamp < 60]
    maximum = int(os.getenv("LLM_RATE_LIMIT_PER_MINUTE", "120"))
    if request.url.path.startswith("/v1/") and len(_recent_requests) >= maximum:
        return JSONResponse({"detail": "Rate limit exceeded", "trace_id": trace_id}, status_code=429)
    if request.url.path.startswith("/v1/"):
        _recent_requests.append(now)
    response = await call_next(request)
    response.headers["X-Trace-Id"] = trace_id
    return response


@app.get("/healthz")
def health() -> dict[str, object]:
    return {"status": "ok", "backends": {name: _backend_label(backend) for name, backend in backends.items()}}


@app.get("/metrics")
def get_metrics() -> dict[str, float | int]:
    return metrics.summary()


@app.post("/v1/generate")
def generate(request: GenerateRequest):
    backend = backends.get(request.model)
    if backend is None:
        raise HTTPException(status_code=404, detail="Unknown model")
    allowlist = {item.strip() for item in os.getenv("LLM_ADAPTER_ALLOWLIST", "").split(",") if item.strip()}
    if request.adapter and allowlist and request.adapter not in allowlist:
        raise HTTPException(status_code=403, detail="Adapter is not allowlisted")
    decision = assess_prompt(request.prompt)
    if decision.blocked:
        payload = {"model": request.model, "adapter": request.adapter, "output": REFUSAL,
                   "backend": "safety_gate", "safety_category": decision.category}
        if request.stream:
            def blocked_events() -> Iterator[str]:
                yield f"data: {json.dumps({'delta': REFUSAL, 'safety_category': decision.category})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(blocked_events(), media_type="text/event-stream")
        return payload
    if request.stream:
        def events() -> Iterator[str]:
            try:
                for chunk in backend.generate(request.prompt, max_new_tokens=request.max_new_tokens, temperature=request.temperature, adapter=request.adapter):
                    yield f"data: {json.dumps({'delta': chunk})}\n\n"
            except ValueError as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    try:
        output = collect(backend, request.prompt, model=request.model, adapter=request.adapter, max_new_tokens=request.max_new_tokens, temperature=request.temperature, metrics=metrics)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"model": request.model, "adapter": request.adapter, "output": output, "backend": _backend_label(backend)}
