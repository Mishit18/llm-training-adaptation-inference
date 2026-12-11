# Data card and acquisition gate

No new combined training corpus is stored in this repository. Therefore this file is a release gate, not invented dataset statistics.

Before training, record for every source: name/version and URL, licence and permitted use, acquisition date, raw-file checksum, language/domain, PII handling, normalization and quality-filter rules, exact/near-duplicate rates, split seed and record IDs, sample provenance, tokenizer version, unique tokens, tokens per epoch, total processed training tokens, validation tokens and test tokens.

Use `llm_systems.data_lineage` to produce the checksum, exact duplicates, lightweight near-duplicate count, length distribution and exact suite-overlap report. It is a small-corpus detector; use scalable MinHash/LSH for a large corpus. A nonzero held-out-suite overlap invalidates an unbiased instruction-quality claim until investigated.

Do not use a dataset merely because it is technically downloadable: its licence, intended use and redistribution terms must be compatible with the experiment.
