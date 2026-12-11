# Mistral-7B QLoRA local serving benchmark

Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MB total). The model used 4,821 MB at idle after loading NF4 Mistral-7B plus the rank-8 QLoRA adapter.

Streaming benchmark: three requests, 48-character prompt, maximum 32 new tokens. The corrected `TextIteratorStreamer` path measured p50 TTFT 0.188 s, mean TTFT 0.494 s, and mean inter-token time about 0.104 s. The first request includes warm-up and had TTFT 1.124 s.

Non-stream benchmark: four requests at concurrency 2, 16-character prompt, maximum 32 new tokens. p50 end-to-end latency was 6.431 s; p95 and p99 were 6.441 s. This server serializes generation work rather than implementing continuous batching, so this is a local reference measurement—not a production capacity claim.

The previous word-chunk implementation was replaced before these streaming figures were produced. It generated whole completions before SSE delivery and is not used for TTFT reporting.
