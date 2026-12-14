---
name: thinking-budget
description: Set up a dynamic thinking budget so a reasoning model stops overthinking. Use when the user wants to cut reasoning tokens, latency or cost for a local reasoning model (Qwen3, DeepSeek-R1 distills, vLLM/Ollama/llama.cpp) or wants to route Codex / Claude Code requests to the right reasoning effort.
---

# Thinking budget

Uses the `enough` package from github.com/TheVaibhavKapoor/enough-llm-overthinking (`pip install git+https://github.com/TheVaibhavKapoor/enough-llm-overthinking`).

1. Find out which model they run and how it is served. Check the server speaks the OpenAI completions API: `curl <base>/v1/models`.
2. Local model:
   - Ask for 50–200 prompts typical of their workload (a text file, one per line). Do not invent them.
   - `enough-dynamic collect prompts.txt --base-url <base>/v1 --model <name>` (full thinking once per prompt; slow).
   - `enough-dynamic fit calibration.jsonl --tolerance 0.05`. Tolerance is the share of answers allowed to differ from full thinking. In the paper's data, 0.05 cost 0.8–3.5 accuracy points and saved 13–34% of thinking; 0.02 cost under 1.1 points and saved 1–16%.
   - Show the fitted tiers and rules, then use `enough-dynamic run --model <name> "<question>"` or call `enough.dynamic.think` from their code.
3. Codex or Claude Code: install the profiles in `setup/codex/` and use `enough-route --run codex|claude "<request>"`. Say clearly that the router is an unevaluated heuristic.
4. Always suggest checking accuracy on problems with known answers before relying on a policy.
