# Safety and refusal limitations

The instruction suite includes refusal cases, but neither Base Mistral nor the experimental adapters are safety-aligned systems. Some generated refusals were unsafe or incomplete; this is recorded as a limitation and must not be presented as solved.

The API provides operational controls—authentication, rate limiting, input limits, adapter allowlists and local-only model loading—not semantic safety guarantees. Do not deploy it for high-risk, harmful, illegal, medical, legal, financial, or self-harm requests without an independently validated moderation and escalation layer.

Future safety work requires a licensed safety dataset separated from evaluation prompts, a defined policy taxonomy, adversarial red-team cases, refusal-quality scoring, and human review. A keyword blocklist alone is not a safe substitute.
