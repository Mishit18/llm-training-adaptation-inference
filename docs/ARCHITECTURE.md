# Architecture map

The project has two intentionally separate execution paths, linked by common evidence and serving contracts.

```text
versioned data -> tokenizer -> Mini-GPT decoder pretraining -> held-out LM evaluation
                                  |                       -> cache / latency benchmark
                                  -> controlled baseline and ablations

licensed instruction data -> Mistral-7B base -> NF4 + LoRA adapter training -> held-out instruction and regression evaluation
                                                                  |
client -> validated API -> local model/adaptor allowlist -> streaming response + latency/TTFT telemetry
```

Mini-GPT is the from-first-principles decoder path. Its recorded modern decoder uses token embeddings, RoPE, RMSNorm, SwiGLU, grouped-query causal self-attention, SDPA where available, residual paths, tied language-model head and KV cache. The matched baseline changes the architectural family to learned positions, LayerNorm, GELU and multi-head attention while holding the recorded comparison protocol fixed.

Mistral-7B is not retrained from scratch. It is loaded locally and adapted through the source QLoRA pipeline. The base weights are NF4-quantized and low-rank adapter weights are trained. Adapter selection is fixed at server startup and requests may select only allowlisted identifiers.

Tensor-level and numerical correctness must remain owned by the source model repositories. This integration layer only makes cross-project provenance, held-out evaluation, API behaviour and report generation consistent. It must not be cited as evidence that a missing ablation or unrun test was completed.
