# QLoRA v2 decision

Candidate: NF4 Mistral-7B, rank-8 LoRA on attention and MLP projections, 512-token context, 100 optimizer steps, seed 42, 5,000-example sampled `yahma/alpaca-cleaned` source set.

Training completed on the local RTX 4060 Laptop GPU in 1,673.7 seconds. It trained 20,971,520 adapter parameters and recorded held-out validation loss 0.9877 on its versioned 1,000-example split.

On the fixed 210-case deterministic instruction suite, it did not beat Base Mistral: task success 35.7% vs 45.2%, format compliance 42.9% vs 54.8%, and constraint satisfaction 69.0% vs 78.6%. The adapter is therefore rejected as the default inference selection.

Decision: retain Base Mistral as the best supported instruction-serving choice. Keep QLoRA v1/v2 only as adaptation experiments. A future candidate must use data demonstrably aligned with the target tasks and must improve both the fixed suite and a newly collected blinded review before promotion.
