# Agent guide: Enough (thinking budgets for reasoning models)

This repo measures LLM overthinking and ships tools that cut it. If the user wants to spend less on reasoning
(tokens, latency, cost), set up the part that matches their situation. Read `setup/README.md` first; it says
what each tool does and how much evidence is behind it.

## Decide which setup applies
1. **They run an open reasoning model themselves** (vLLM, SGLang, llama.cpp, Ollama; Qwen3, DeepSeek-R1 distills, ...):
   * Quick start: `python -m enough.budget --model <name> --preset default "<question>"` (fixed best rule from the paper).
   * Best: a dynamic policy fitted to *their* model and requests, without labels:
     `enough-dynamic collect prompts.txt --model <name>` → `enough-dynamic fit calibration.jsonl` → `enough-dynamic run --model <name> "<question>"`.
     Ask for 50–200 typical prompts (one per line). Collection runs full thinking once per prompt, so warn about the time.
2. **They use Codex**: copy `setup/codex/*.config.toml` to `~/.codex/`, then use `enough-route --run codex "<request>"`.
3. **They use Claude Code**: `enough-route --run claude "<request>"`, or merge `setup/claude-code/settings.json` into `.claude/settings.json` for a fixed budget. Models with adaptive reasoning ignore `MAX_THINKING_TOKENS`.

## Rules
* Install with `pip install -e .` (Python ≥ 3.10; the clients need only the standard library).
* Never present the router's tiers or the default numbers as measured on the user's model. Only `enough-dynamic fit` measures their model.
* Before switching a user to a policy, have them check accuracy on a few dozen problems with known answers.
* Tests: `python -m pytest -q`.
