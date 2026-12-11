# Unquantized Mistral-7B LoRA preflight

The available GPU is an RTX 4060 Laptop GPU with 8,188 MB total memory. A 7B-parameter base in FP16 alone needs roughly 14 GB for weights (`7e9 × 2 bytes`), before LoRA activations, gradients, optimizer state, CUDA workspace or KV cache. The observed NF4 QLoRA server used 4,821 MB at idle.

Therefore a GPU-resident unquantized FP16 Mistral-7B LoRA run cannot fit this documented hardware. It was not launched merely to create an out-of-memory failure. CPU/offloaded loading would not be a compute- or latency-matched comparison and is not reported as such.

To complete a valid Base vs LoRA vs QLoRA comparison, use a >=24 GB GPU and exactly the same versioned Alpaca split, sequence length, effective batch size, steps, seed and held-out suite. This is a hardware-blocked experiment, not a negative quality result.
