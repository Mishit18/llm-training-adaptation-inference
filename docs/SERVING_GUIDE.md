# Serving guide and security boundary

The API accepts `POST /v1/generate` and supports server-sent events with `stream: true`. It records latency and TTFT for completed non-stream requests. The process never downloads model code: model roots, configs and adapter paths must be supplied by local environment variables.

Set `LLM_API_KEY` to require `X-API-Key`; set `LLM_ADAPTER_ALLOWLIST` to a comma-separated list of adapter identifiers. A request has a hard prompt and output limit enforced by Pydantic. Every response includes `X-Trace-Id`; prompts are intentionally not written to the metrics endpoint.

This is a single-process reference server, not a claim of multi-tenant production readiness. Add a reverse proxy, secret manager, per-principal distributed rate limiter, auth rotation, container image scan and deployment-specific resource limits before external deployment.

## Local real-model container

The published image deliberately excludes checkpoints and source checkouts. Run real local models by mounting the explicitly versioned local assets read-only:

```powershell
$env:MINI_GPT_HOST_PATH = 'D:\GITHUB\ML PROJECTS\mini-gpt'
$env:QLORA_HOST_PATH = 'D:\GITHUB\ML PROJECTS\mistral-7b-qlora-lora-finetuning'
docker compose -f docker-compose.local-models.yml up
```

This profile keeps weights outside the image while allowing the same versioned container to use real backends. `/healthz` must report `local_model` for the configured backend before reporting a real-model benchmark.

## Safety boundary

Before generation, the API blocks the documented operationally harmful request categories (security-control evasion, malware, weapon construction, and self-harm methods) with a fixed safe response. This is request-time defense in depth, not evidence that either underlying model is safety-aligned. Run the refusal-suite regression tests on every policy change.
