# Mini-GPT controlled reruns

All runs used TinyStories, seed 42, the same 5,000/500 source sample, 512-token context, batch size 8, gradient accumulation 4, AdamW schedule, mixed precision and the recorded RTX 4060 Laptop GPU. These are fresh reruns, not copied historical summaries.

| Run | Epochs | Processed tokens | Best validation PPL | Isolated change |
|---|---:|---:|---:|---|
| Matched baseline | 5 | 5,092,585 | 19.49 | Learned positions + LayerNorm + GELU + full MHA |
| Learned-position ablation | 3 | 3,055,551 | 25.06 | RoPE -> learned positions |
| GELU ablation | 3 | 3,055,551 | 21.41 | SwiGLU -> GELU |
| Full-MHA ablation | 3 | 3,055,551 | 19.20 | GQA -> full MHA |
| LayerNorm ablation | 3 | 3,055,551 | 19.06 | RMSNorm -> LayerNorm |

The three focused ablations have a smaller three-epoch budget than the five-epoch matched baseline, so they must not be used to claim that one isolated component is superior to the complete modern model. Their value is controlled, reproducible directional evidence under their stated budgets. The existing separately trained modern five-epoch result remains PPL 14.25; it is not rerun in this batch.
