---
title: "Enough: How Much Do Small Reasoning Models Overthink, and Can a Churn-Adaptive Stopping Rule Fix It?"
author: "Vaibhav Kapoor"
abstract: |
  Reasoning language models keep thinking long after they have found their answer. We measure this on 8,480 public reasoning traces from four small open models (Qwen3-0.6B, 1.7B and 4B, DeepSeek-R1-Distill-Qwen-1.5B) on GSM8K, MATH-500 and AIME, where the model's current answer was probed every ~128 thinking tokens. On traces that end correct, **50–70% of all thinking happens after the answer has settled for good**. An oracle that stopped exactly at that point would save 39–60% of thinking tokens at no loss of accuracy.
  We then test the hypothesis that a label-free stopping rule should adapt to difficulty: it should demand more answer agreement on problems where the model keeps changing its mind. Our rule, **Enough**, requires $k_0 + \lfloor \alpha \cdot \text{switches} \rfloor$ agreeing probes and a minimum answer confidence. Under grouped 5-fold cross-validation with accuracy held within 2 points of full thinking, Enough saves 8–32% of tokens, including probe overhead. **It does not beat the best simple baseline overall**, which saves 14–32%; it ties on R1-Distill and loses on the three Qwen3 models. A post hoc split shows why: Enough spends 53–133 fewer tokens per problem than the best baseline on easy problems (significant for 3 of 4 models), but much more on hard ones, where the baseline saves by cutting off long, often-failing traces. The main obstacle is *premature agreement*: in 34–46% of traces, three consecutive probes agree on an answer the model later abandons. We release all code, an online controller with tests, and a Colab notebook.
---

# 1. Problem statement

Reasoning models such as OpenAI o1, DeepSeek-R1 and Qwen3 in thinking mode write a long chain of thought before answering. This helps on hard problems but wastes compute on easy ones. Chen et al. [1] showed that o1-like models spend 1,953% more tokens than ordinary models on "what is 2+3?", and that the first solution round is usually already correct. Every extra token costs money, latency and energy.

The practical question is **when to stop thinking**, decided *online* (while generating) and *without the correct answer*. Stopping too late wastes tokens. Stopping too early loses accuracy, and on hard problems the model genuinely needs to keep exploring [2].

We ask three questions:

* **Q1 (measurement).** How much of the thinking in small open reasoning models happens after the answer has already settled, and how does this vary with difficulty?
* **Q2 (method).** Does a stopping rule that adapts to an online difficulty signal beat fixed rules?
* **Q3 (robustness).** Do the selected rules transfer between models?

# 2. Hypotheses

* **H1.** A large share (more than a third) of thinking tokens on correct traces comes after the final answer first appears and stays unchanged. The share is larger on easier problems.
* **H2 (main).** Requiring more probe agreement when the model's probed answer has changed more often ("churn") gives a better accuracy/token trade-off than fixed-agreement rules. Specifically, at matched held-out accuracy tolerance, Enough uses fewer tokens than the best of the fixed-budget, consistency, and consistency+confidence rule families.
* **H3.** Thresholds chosen on three models keep their savings on a fourth.

H1 and H2 were fixed before running the experiments. The exploratory variant in §5.5 and the easy/hard split in §5.4 were added afterwards and are labelled as such.

# 3. Related work

We build on five lines of work; see `literature/README.md` for a fuller review.

1. **Overthinking.** Chen et al. [1] defined outcome and process efficiency and showed later solution rounds add little. They fix it with training on shortened traces, which needs labels.
2. **Underthinking.** Wang et al. [2] showed wrong answers come with far more thought switching (418% more) and tokens (225% more). This motivates our use of answer churn as a difficulty signal.
3. **Survey.** Sui et al. [3] organise efficient-reasoning methods into model-, output- and input-based approaches. Our rule is an output-based, training-free dynamic stopping method.
4. **Dynamic early exit (DEER).** Yang et al. [4] stop at "transition points" when the confidence of a trial answer is high, cutting chain-of-thought length by 19–80% while keeping or improving accuracy.
5. **Certaindex / Dynasor.** Fu et al. [5] probe intermediate answers and stop when they agree, which is the closest prior work to our consistency baseline.

Our data come from Liu's "Settled but Still Thinking" study [6], which compares label-free rules on the same traces and also reports late answer flips. Zhai et al. [7] measure step-level redundancy of 61–93% in larger models. Our contribution is a pre-specified test of *difficulty-adaptive* agreement, a measurement of the gap between the oracle and practical rules, and the premature-agreement analysis that explains it.

# 4. Method

## 4.1 Data

We use the probed traces released by Liu [6] (commit `021b621`): four models, 1,060 problems (500 GSM8K test problems, MATH-500, AIME 2024 and 2025), two samples per problem, 8,480 traces in total. Sampling used temperature 0.6, a budget of 8,192 tokens, and a greedy forced-answer probe (`</think> ... \boxed{`) about every 128 thinking tokens. Each probe records its answer, log-probability and a running count of hesitation words. The thinking text itself is not released.

We wrote our own loader, grader (string normalisation plus `math-verify` [8] symbolic equivalence) and rule engine; no code from [6] is reused. Following [6], when the model finished thinking on its own and boxed its own answer, that natural answer is the full-thinking answer.

## 4.2 Cost accounting

A rule that reads probes must pay for them. Each probe costs 11 prompt tokens plus the answer length (characters + 1), the same accounting as [6]. Rules that read probes pay for every probe from the first one they need up to where they stop. A fixed budget pays only for one forced answer at its cap. Full thinking pays no probe cost. **All savings below are net of probe cost**, relative to full-thinking tokens.

## 4.3 Stopping rules

Let $c_j$ be the answer class at probe $j$ (equivalent answers share a class), $s_j$ the current streak of identical consecutive answers, $p_j$ the probability of the probed answer, and $w_j$ the number of answer switches so far.

| Family | Stop at probe $j$ when | Grid |
|---|---|---|
| Fixed budget | thinking tokens $\ge B$ | 9 values |
| Consistency | $s_j \ge k$ and $t_j \ge t_{\min}$ | 32 |
| Consistency + confidence | ... and $p_j \ge \tau$ | 144 |
| **Enough (ours)** | $s_j \ge \min(k_{\max},\ k_0 + \lfloor \alpha w_j \rfloor)$, $p_j \ge \tau$, $t_j \ge t_{\min}$ | 576 |
| Enough-relative (exploratory) | $s_j \ge k_0$, answer unchanged for $\ge \rho$ of all thinking so far, $p_j \ge \tau$ | 240 |

"Best baseline" chooses from the union of the three baseline families. Enough reads every probe from the start, since it counts switches from the start; this is conservative and charges it more probe cost than consistency rules with $t_{\min} > 0$.

Enough is implemented both offline (vectorised over all traces) and as an online controller (`enough/controller.py`). A unit test checks that the two give identical stopping points on 200 random traces.

## 4.4 Evaluation protocol

For each model and family we use **5-fold cross-validation grouped by problem**, so both samples of a problem are in the same fold. On the training folds we pick the cheapest rule whose accuracy is within a tolerance (0.5 or 2 points) of full thinking. We then report its held-out accuracy and token saving. Differences between Enough and the best baseline are tested with a paired bootstrap over problems (2,000 resamples, 95% intervals). For transfer (H3), we select on three models pooled and test on the fourth.

Reproduce everything on a CPU in about two minutes: `python scripts/run_experiments.py && python scripts/make_figures.py`.

# 5. Results

## 5.1 H1: overthinking is large (supported)

| Model | Full-thinking accuracy | Thinking tokens | Thinking after settle (correct traces) | Oracle settle-stop saving |
|---|---|---|---|---|
| Qwen3-0.6B | 71.7% | 3,009 | 50.1% | 38.5% |
| Qwen3-1.7B | 86.4% | 3,190 | 65.3% | 53.2% |
| Qwen3-4B | 92.0% | 3,138 | 70.3% | 60.4% |
| R1-Distill-1.5B | 82.1% | 2,959 | 58.4% | 45.3% |

![Share of thinking after the answer settled, by difficulty](figures/fig1_settle.png)

On correct traces, half to 70% of thinking comes after the final answer has appeared and stopped changing. **Larger models overthink more**: the share rises from 50% (0.6B) to 70% (4B). As predicted, the share falls with difficulty, e.g. for Qwen3-4B from 77% on MATH levels 1–2 to 45% on AIME. H1 is supported.

## 5.2 H2: churn-adaptive agreement does not beat the best baseline (not supported)

Held-out results, accuracy tolerance 2 points:

| Model | Consistency + confidence | Best baseline | **Enough** |
|---|---|---|---|
| Qwen3-0.6B | −1.75 pts / 15.0% | −2.03 / **26.0%** | −2.03 / 12.6% |
| Qwen3-1.7B | −2.08 / 12.3% | −2.08 / **13.9%** | −2.08 / 7.8% |
| Qwen3-4B | −1.89 / **17.9%** | −1.89 / **17.9%** | −2.17 / 15.2% |
| R1-Distill-1.5B | −1.89 / 32.0% | −1.89 / 32.0% | −1.89 / **32.2%** |

Cells are held-out accuracy change and net token saving.

Paired bootstrap of Enough minus best baseline in tokens per problem: Qwen3-0.6B **+405** [+308, +503], Qwen3-1.7B **+192** [+119, +269], Qwen3-4B **+84** [+20, +150], R1-Distill −5 [−26, +16]. Enough is significantly more expensive on three models and tied on one. **H2 is not supported.**

At the strict 0.5-point tolerance, held-out savings are at most 5.0% for every family on the three Qwen3 models. R1-Distill is the exception, where consistency+confidence saves 20.2% and Enough 18.1%.

![Accuracy and cost of every candidate rule](figures/fig2_frontier.png)

## 5.3 Why: premature agreement

Even the oracle saving (39–60%) is far above what label-free rules achieve (8–32%). The reason is visible in the probes:

| Model | Three agreeing probes on an answer later abandoned | ... on a wrong answer, when the trace ends correct |
|---|---|---|
| Qwen3-0.6B | 45.8% of traces | 25.5% |
| Qwen3-1.7B | 35.9% | 25.8% |
| Qwen3-4B | 34.3% | 28.3% |
| R1-Distill-1.5B | 37.3% | 22.6% |

In about a quarter of the traces that end correct, the model at some point gave the same *wrong* answer three probes in a row, then recovered. Any rule based on agreement will stop on some of these. For Qwen3-4B, stopping after two agreeing probes keeps only 49.6% accuracy, against 92.0% for full thinking.

## 5.4 Where Enough does help: easy problems (post hoc)

![Held-out savings by difficulty](figures/fig3_savings_by_difficulty.png)

Splitting the 2-point results by difficulty shows the two families save tokens in different places:

| Model | Easy (GSM8K, MATH L1–2): Enough − best baseline | Hard (MATH L5, AIME): Enough − best baseline |
|---|---|---|
| Qwen3-0.6B | −51 tokens [−112, +13] | +1,767 [+1,451, +2,107] |
| Qwen3-1.7B | **−114** [−172, −55] | +1,075 [+814, +1,331] |
| Qwen3-4B | **−133** [−184, −78] | +595 [+384, +814] |
| R1-Distill-1.5B | **−53** [−71, −36] | +115 [+27, +189] |

On easy problems, which is exactly the "overthinking" case, Enough uses significantly fewer tokens than the best baseline for three of four models. On Qwen3-1.7B this costs a small but significant 0.87 points of accuracy [−1.66, −0.08]; the other models show no significant accuracy difference. On hard problems the best baseline saves far more (for the two smaller Qwen3 models it is usually a fixed budget of 4–6K tokens) by truncating long traces that usually fail anyway. Enough is designed to keep thinking on those traces. Because this split was chosen after seeing the main result, treat it as a hypothesis for future work, not a confirmed finding.

## 5.5 Exploratory variant

Enough-relative requires the current answer to have survived a fraction $\rho$ of all thinking so far. It did not help: 7.0–27.8% savings at 2 points, below both Enough and the best baseline on every model. We stopped method development here, to avoid fitting the method to this benchmark.

## 5.6 H3: transfer (mixed)

Selecting on three models and testing on the fourth at 2 points, the best baseline keeps 22.5–30.6% savings on the Qwen3 models. Its accuracy drops by 2.4–3.4 points, beyond the tolerance. Enough keeps 11.3–19.5% with drops of 2.2–3.9 points. Neither family transfers cleanly to R1-Distill: both choose rules that save nothing there (savings of −1.1% and −4.8%). H3 is only partly supported: savings transfer within the Qwen3 family, but accuracy control does not.

# 6. Discussion

**What we learned.** Overthinking in small reasoning models is large and grows with model size (H1). But the obvious label-free signal, "the answer stopped changing", is undermined by premature agreement. Models often settle briefly on a wrong answer and then correct themselves, so agreement-based rules must be conservative, and that conservatism eats most of the available saving. Making the agreement requirement depend on churn (our H2) moves savings from hard problems to easy ones but does not raise the total.

**Practical advice.** For these models, a tuned consistency+confidence rule or a plain fixed budget gives the best overall trade-off. If the goal is specifically to avoid wasting compute on *easy* queries while protecting hard ones, a churn-adaptive rule such as Enough is a reasonable choice. Combining the two, Enough on easy problems with a budget cap for hard ones, is a natural next experiment. Probes also cost about 12% overhead at a 128-token interval, so probing less often early in the trace is another cheap improvement.

**What would close the gap.** Signals that distinguish "settled" from "temporarily stuck on a wrong answer": verification-style probes, hidden-state probes, or training the model to signal its own completion, as in [1] and [4].

# 7. Limitations

* **Offline simulation.** Stopping is simulated on existing traces. In a live system, stopping changes nothing downstream, but the controller's probe prompts may differ slightly from those used to collect the data.
* **Small models and math only.** Four models up to 4B parameters, math benchmarks only. Larger models may agree prematurely less often.
* **Two samples per problem** and one sampling temperature.
* **Grading** uses `math-verify`; a different grader could change a few labels.
* **Post hoc analyses** (§5.4, §5.5) were chosen after seeing the main result.
* **The Colab notebook** (`notebooks/enough_colab_demo.ipynb`) has not been run end to end by the author; no result in this paper comes from it.

# 8. Reproducibility and AI use

All numbers come from `scripts/run_experiments.py`, which downloads the traces at a pinned commit; results are in `results/results.json` and `results/tables.md`. The data source repository has no license file, so the traces are downloaded, not redistributed. Code, analysis and drafting were done with substantial help from an AI assistant (Claude, Anthropic). The author directed the project, and every number was produced by the released scripts.

# References

[1] X. Chen et al. *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs.* arXiv:2412.21187, 2024. ICML 2025.

[2] Y. Wang et al. *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585, 2025. NeurIPS 2025.

[3] Y. Sui et al. *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models.* arXiv:2503.16419, 2025. TMLR.

[4] C. Yang et al. *Dynamic Early Exit in Reasoning Models.* arXiv:2504.15895, 2025. ICLR 2026.

[5] Y. Fu et al. *Efficiently Serving LLM Reasoning Programs with Certaindex.* arXiv:2412.20993, 2024 (v2: *Efficiently Scaling LLM Reasoning with Certaindex*). NeurIPS 2025.

[6] X. Liu. *Settled but Still Thinking: when do small reasoning models think themselves out of a correct answer?* Code and data: github.com/bob0612/small-lrm-overthinking, 2026.

[7] Z. Zhai, X. You, W. Yan, X. Wang. *How Much Thinking is Enough? Quantifying and Understanding Redundancy in LLM Reasoning.* github.com/zhiyuanZhai20/how-much-thinking-is-enough, 2026.

[8] Hugging Face. *Math-Verify.* github.com/huggingface/Math-Verify.
