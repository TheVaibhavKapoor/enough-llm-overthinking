<p align="center">
  <img src="assets/logo.svg" alt="Enough" width="520">
</p>

<p align="center">
  <b>Reasoning models keep thinking long after they've found the answer.<br>Enough measures how much, and tests a rule that stops them.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-FF6B4A"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/enough-llm-overthinking/blob/main/notebooks/enough_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0B1020">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3B5B92">
  <img alt="Tests" src="https://img.shields.io/badge/tests-17%20passing-2EA043">
</p>

<p align="center">
  <a href="assets/enough-explainer.mp4"><img src="assets/enough-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/enough-explainer.mp4">Watch the narrated explainer (85 s)</a> · <a href="assets/enough-launch.mp4">22-second teaser</a></sub>
</p>

---

## Use it now

Look at each request first, then decide how much thinking it gets:

* **Your own reasoning model** (vLLM, SGLang, llama.cpp, Ollama): `enough-dynamic` learns a budget policy for *your* model from 50–200 unlabelled prompts and applies it per request. Or use `enough-budget` with the paper's best rule.
* **Codex / Claude Code:** `enough-route --run codex "<request>"` scores the request and launches the agent at low, medium or high reasoning effort.
* Opening this repo in Codex or Claude Code? `AGENTS.md` / `CLAUDE.md` tell the agent how to set it up for you.

Commands, settings and a clear split between what the paper measured and what is extra engineering: [`setup/`](setup/README.md).

## The problem: overthinking

Reasoning LLMs (o1, DeepSeek-R1, Qwen3 thinking mode) write a long chain of thought before answering. On easy questions most of it is wasted: they find the answer, then keep re-checking it. You pay for every one of those tokens in money, latency and energy.

This is problem **#1** in my series on 100 open problems in AI.

## What we found

We analysed **8,480 public reasoning traces** from four small open models (Qwen3-0.6B, 1.7B, 4B and DeepSeek-R1-Distill-Qwen-1.5B) on GSM8K, MATH-500 and AIME. In these traces the model's current answer was probed every ~128 thinking tokens.

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | R1-Distill-1.5B |
|---|---|---|---|---|
| Thinking after the answer had already settled (mean per correct trace) | **50%** | **65%** | **70%** | **58%** |
| Saving if you could stop exactly at that point (oracle) | 39% | 53% | 60% | 45% |
| Saving with the best label-free rule, ≤2 pts accuracy loss (held-out) | 26% | 14% | 18% | 32% |
| Saving with **Enough** (≤2 pts) | 13% | 8% | 15% | 32% |
| Saving with Enough + token cap (≤2 pts, exploratory) | 19% | 11% | 10% | 36% |
| Saving with best baseline + token cap (≤2 pts, exploratory) | **28%** | **16%** | **21%** | **37%** |

* **Overthinking is big.** On average, half to 70% of a correct trace's thinking (47–66% of all thinking tokens) happens after the final answer has appeared and stopped changing. Among the three Qwen3 sizes the share is higher for larger models.
* **The obvious fix leaves most of the saving on the table.** In 34–46% of traces the model agrees with itself three probes in a row on an answer it later abandons. We call this *premature agreement*, and it makes every "stop when the answer stops changing" rule conservative.
* **Our churn-adaptive rule did not beat the best simple baseline overall** (tie on R1-Distill, worse on Qwen3). We report that plainly. It does spend **49–133 fewer tokens per problem on easy problems** than the best baseline (significant on 3 of 4 models, 53–133 tokens; post hoc). Its weakness is hard problems, where it keeps thinking.
* 🔍 **Exploratory: a token cap helps, but it helps the baseline more.** Enough plus a cap beats the uncapped baseline on R1-Distill (35.8% vs 32.0%). But a capped consistency+confidence baseline is better still on every model, so the gain comes from the cap, not from churn adaptivity.
* 🔍 **Exploratory: a fairer grid.** Enough's original grid did not contain the best baseline. On a wider grid that does, Enough beats the baseline on Qwen3-4B (21.2% vs 17.9%, at a slightly larger accuracy cost), ties on two models and still loses on Qwen3-0.6B.

Full details, with confidence intervals, are in the [paper](paper/paper.pdf) ([markdown](paper/paper.md)).

<p align="center"><img src="paper/figures/fig1_settle.png" width="720" alt="Share of thinking after the answer settled"></p>

## The Enough rule

Every ~128 thinking tokens, force the model to box its current answer. Stop thinking when

```
consecutive agreeing probes  >=  min(kmax, k0 + floor(alpha × answer_switches_so_far))
and   probability of the probed answer  >=  tau
```

A model that settles quickly can stop after `k0` agreeing probes. A model that keeps changing its mind has to show longer agreement first.

```python
from enough.controller import EnoughController

ctl = EnoughController(k0=2, alpha=1.0, tau=0.5, kmax=10)
while thinking:
    text += generate(128)                 # 128 more thinking tokens
    answer, prob = probe(text)            # "</think> The final answer is \boxed{" + greedy decode
    if ctl.update(answer, prob, n_tokens):
        break                             # enough thinking; let the model answer
```

The online controller makes exactly the same decisions as the offline evaluator; a test checks this on 200 random traces.

## Reproduce every number (CPU, ~5 minutes)

```bash
git clone https://github.com/TheVaibhavKapoor/enough-llm-overthinking
cd enough-llm-overthinking
pip install -r requirements.txt
python -m pytest -q tests                  # 8 tests
python scripts/run_experiments.py          # downloads the traces, writes results/results.json
python scripts/make_figures.py             # paper/figures/*.png and results/tables.md
```

To try it live on a free GPU, open the [Colab notebook](notebooks/enough_colab_demo.ipynb). It runs Qwen3-0.6B with and without Enough. *(Not yet run end to end by the author; the paper's numbers come from the offline scripts.)*

## Repository layout

| Path | What it is |
|---|---|
| `enough/` | Loader, grader, stopping rules, cross-validated evaluation, online controller |
| `scripts/` | `run_experiments.py` (all experiments), `make_figures.py` (figures and tables) |
| `results/` | `results.json` (every number) and `tables.md` |
| `paper/` | The research paper (Markdown, HTML, PDF) and figures |
| `literature/` | Review of the 5 key papers on overthinking and early exit |
| `notebooks/` | Colab live demo |
| `assets/` | Logo, narrated explainer video, teaser video |
| `video/` | Script and source of both videos: narration (Kokoro TTS), scenes, soundtrack and render scripts. See [`video/README.md`](video/README.md) |

## Data and credit

The traces come from Liu Xuanzhi's [*Settled but Still Thinking*](https://github.com/bob0612/small-lrm-overthinking), pinned to commit `021b621`. That repository has no license, so the data is downloaded at run time and not copied here. All code in this repository was written independently. Related work: Chen et al. 2024 (overthinking), Wang et al. 2025 (underthinking), Sui et al. 2025 (survey), Yang et al. 2025 (DEER), and Fu et al. 2024 (Certaindex/Dynasor). See [`literature/`](literature/README.md).

## Citation

```bibtex
@misc{kapoor2026enough,
  title  = {Enough: How Much Do Small Reasoning Models Overthink, and Can a Churn-Adaptive Stopping Rule Fix It?},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/enough-llm-overthinking}
}
```

Built with substantial help from an AI assistant (Claude, Anthropic). Every number comes from the scripts in this repository. MIT licensed.
