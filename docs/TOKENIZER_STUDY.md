# Bounded tokenizer study protocol

The existing Mini-GPT and Mistral paths retain their compatible tokenizers; their perplexities are not comparable across tokenizers. For a new Mini-GPT corpus, compare exactly two candidate tokenizers on the same frozen corpus sample:

1. compatible existing tokenizer;
2. BPE or SentencePiece unigram with the chosen vocabulary budget.

For each, save vocabulary size, tokens per whitespace word, sequence-length quantiles at the training context window, unknown/byte-fallback behaviour, encoding throughput, and number of usable packed examples. Select the tokenizer from these saved measurements and document its version/checksum in the run manifest. This keeps the study bounded and avoids retraining merely to produce a tokenizer keyword.
