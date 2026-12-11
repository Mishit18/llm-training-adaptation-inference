# Safety and refusal limitations

The instruction suite includes refusal cases, but neither Base Mistral nor the experimental adapters are safety-aligned systems. Historical direct-model generations included unsafe or incomplete refusals. The serving API now applies a tested request-time block for documented high-risk operational categories before either backend is invoked; this mitigates those API cases but must not be presented as intrinsic model alignment.

The API provides operational controls—authentication, rate limiting, input limits, adapter allowlists and local-only model loading—not semantic safety guarantees. Do not deploy it for high-risk, harmful, illegal, medical, legal, financial, or self-harm requests without an independently validated moderation and escalation layer.

Future safety work requires a licensed safety dataset separated from evaluation prompts, a defined policy taxonomy, adversarial red-team cases, refusal-quality scoring, and human review. A keyword blocklist alone is not a safe substitute.
