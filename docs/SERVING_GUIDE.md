# Serving guide and security boundary

The API accepts `POST /v1/generate` and supports server-sent events with `stream: true`. It records latency and TTFT for completed non-stream requests. The process never downloads model code: model roots, configs and adapter paths must be supplied by local environment variables.

Set `LLM_API_KEY` to require `X-API-Key`; set `LLM_ADAPTER_ALLOWLIST` to a comma-separated list of adapter identifiers. A request has a hard prompt and output limit enforced by Pydantic. Every response includes `X-Trace-Id`; prompts are intentionally not written to the metrics endpoint.

This is a single-process reference server, not a claim of multi-tenant production readiness. Add a reverse proxy, secret manager, per-principal distributed rate limiter, auth rotation, container image scan and deployment-specific resource limits before external deployment.
