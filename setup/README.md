# Use it now: dynamic thinking budgets

Reasoning models overthink most on easy requests and need room on hard ones, so one fixed budget for
everything is the wrong tool. This folder turns the paper into a working setup that **looks at each request
first and then decides how much thinking it gets**.

| You use | Tool | What it does |
|---|---|---|
| A local reasoning model (vLLM, SGLang, llama.cpp, Ollama) | `enough-dynamic` | Learns a budget policy for *your* model and *your* requests from 50–200 unlabelled prompts, then applies it per request |
| A local reasoning model, no calibration | `enough-budget` | The best single rule from the paper (agreement + confidence + token cap) with per-model presets |
| Codex | `enough-route --run codex` + profiles in `codex/` | Scores the request, then launches Codex at low, medium or high reasoning effort |
| Claude Code | `enough-route --run claude`, or `claude-code/settings.json` | Same routing via `MAX_THINKING_TOKENS`, or one fixed budget |
| Claude Code, guided | `claude-code/skills/thinking-budget/` | A skill that walks Claude through setting up the above for you |

Install: `pip install git+https://github.com/TheVaibhavKapoor/enough-llm-overthinking` (Python ≥ 3.10; the
clients use only the standard library). The repo's `AGENTS.md` / `CLAUDE.md` tell Codex and Claude Code how to
set it up if you open the repo in them.

## 1. Local model: a policy fitted to you (`enough-dynamic`)

```bash
vllm serve Qwen/Qwen3-4B                                     # any OpenAI-compatible completions server
enough-dynamic collect prompts.txt --model Qwen/Qwen3-4B     # 50-200 typical prompts, one per line (slow: full thinking)
enough-dynamic fit calibration.jsonl --tolerance 0.05        # -> policy.json
enough-dynamic run --model Qwen/Qwen3-4B "your question"     # thinks one chunk, picks a tier, applies its rule
```

How it decides, per request:
1. Think for 128 tokens, then ask for a quick answer and its probability.
2. Place the request in a tier: quick answer confident / unsure / missing × prompt short / long.
3. Apply that tier's rule for the rest of the thinking: a token cap, "the last k answers agree with probability ≥ τ", or both.

`fit` needs **no gold answers**. It picks, for each tier, the cheapest rule whose answers agree with your model's
own full-thinking answer on at least 1 − tolerance of the calibration prompts. It also checks on held-out folds
whether tiers beat a single rule, and falls back to one rule when they don't.

## 2. Local model, no calibration (`enough-budget`)

```bash
enough-budget --model Qwen/Qwen3-4B --preset qwen3-4b "your question"
```

| preset | rule | held-out saving / accuracy change (paper) |
|---|---|---|
| `qwen3-0.6b` | cap at 4,096 thinking tokens | 27.6% / −1.98 pts |
| `qwen3-1.7b` | 3 agreeing probes, p ≥ 0.9, after 1,024 tokens; cap 6,144 | 15.5% / −2.08 pts |
| `qwen3-4b` | 2 agreeing probes, p ≥ 0.9, after 1,024 tokens; cap 6,144 | 21.2% / −1.79 pts |
| `r1-distill-1.5b` | 3 agreeing probes, p ≥ 0.7, after 512 tokens; cap 4,096 | 37.3% / −1.98 pts |
| `default` | 3 agreeing probes, p ≥ 0.9, after 1,024 tokens; cap 6,144 | not tuned |

## 3. Codex and Claude Code (`enough-route`)

Hosted agents don't expose per-step control, so the dynamic part happens before the agent starts:

```bash
cp setup/codex/*.config.toml ~/.codex/                       # light / standard / deep profiles
enough-route "rename foo to bar in utils.py"                 # -> light (prints why)
enough-route --run codex "why does the cache test fail intermittently on CI?"   # -> codex --profile deep ...
enough-route --run claude "design a migration plan for the billing tables"      # -> MAX_THINKING_TOKENS=32000 claude ...
```

| tier | Codex `model_reasoning_effort` | Claude Code `MAX_THINKING_TOKENS` |
|---|---|---|
| light | low | 4,000 |
| standard | medium | 16,000 |
| deep | high | 32,000 |

Override with `--tier`, or edit `TIERS` and the cue lists in `enough/route.py`. Per Claude Code's
documentation, models with adaptive reasoning ignore `MAX_THINKING_TOKENS`; for those, routing only changes
anything through the model's own effort setting.

## What is measured and what is not

| Part | Evidence |
|---|---|
| Overthinking is large: 47–66% of thinking comes after the answer has settled | Paper, pre-registered (H1) |
| Agreement + confidence + cap is the best single rule; presets | Paper §5.6, held-out cross-validation, 4 small models on math |
| Per-tier rules (prompt length × quick-answer confidence) vs one rule | `scripts/exploratory_dynamic_budget.py`, held out, with gold labels: better on Qwen3-1.7B (−227 tokens per problem [−295, −163], same accuracy), ties on Qwen3-4B and R1-Distill, worse on Qwen3-0.6B (+98 [+43, +155]). That is why `fit` checks before using tiers. |
| Label-free fitting (agreement with the model's own full answer) | Same script, scored against gold: tolerance 0.02 → 1–16% saving, ≤ 1.1 pts lost; 0.05 → 13–34% saving, 0.8–3.5 pts lost; 0.08 → 21–44%, 2.3–6.3 pts lost |
| The router's tiers, cues and token numbers | **Not evaluated.** A transparent heuristic built on the paper's observation that waste concentrates on easy requests |
| Anything on frontier models or coding work | **Not measured** |

Check accuracy on a few dozen problems with known answers before relying on any policy.
