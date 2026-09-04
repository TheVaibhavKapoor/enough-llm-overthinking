---
title: "Enough: How Much Do Small Reasoning Models Overthink, and Can a Churn-Adaptive Stopping Rule Fix It?"
author: "Vaibhav Kapoor"
abstract: |
  Reasoning language models keep thinking long after they have found their answer. We measure this on 8,480 public reasoning traces from four small open models (Qwen3-0.6B, 1.7B and 4B, DeepSeek-R1-Distill-Qwen-1.5B) on GSM8K, MATH-500 and AIME, where the model's current answer was probed every ~128 thinking tokens. On traces that end correct, **on average 50–70% of a trace's thinking happens after the answer has settled for good** (47–66% of all thinking tokens). An oracle that stopped exactly at that point, paying nothing for probes, would save 39–60% of thinking tokens at no loss of accuracy.
  We then test the hypothesis that a label-free stopping rule should adapt to difficulty: it should demand more answer agreement on problems where the model keeps changing its mind. Our rule, **Enough**, requires $k_0 + \lfloor \alpha \cdot \text{switches} \rfloor$ agreeing probes and a minimum answer confidence. Under grouped 5-fold cross-validation with accuracy held within 2 points of full thinking, Enough saves 8–32% of tokens, including probe overhead. **It does not beat the best simple baseline overall**, which saves 14–32%; it ties on R1-Distill and loses on the three Qwen3 models. A post hoc split shows why: Enough spends 49–133 fewer tokens per problem than the best baseline on easy problems (significant for 3 of 4 models, 53–133 tokens), but much more on hard ones, where the baseline saves by cutting off long, often-failing traces. The main obstacle is *premature agreement*: in 34–46% of traces, three consecutive probes agree on an answer the model later abandons. Exploratory fairness checks sharpen the negative result. Enough with a fixed token cap beats the uncapped best baseline on R1-Distill (35.8% vs 32.0% saved), but a capped version of the baseline does better still on every model (e.g. 37.3% on R1-Distill), so the gain comes from the cap, not from churn adaptivity. A wider Enough grid that contains consistency+confidence as a special case saves significantly more than the best baseline on Qwen3-4B (21.2% vs 17.9%), but at a slightly larger accuracy cost, and ties or loses on the other models. We release all code, an online controller with tests, and a Colab notebook.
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

These hypotheses were written down during development, while the code was being built; they were **not formally pre-registered**, and the repository history cannot show that they predate every look at the data. We report them as stated and do not change them. The exploratory variants in §5.5–§5.7 and the easy/hard split in §5.4 were added after the main results and are labelled as such.

# 3. Related work

We build on five lines of work; see `literature/README.md` for a fuller review.

1. **Overthinking.** Chen et al. [1] defined outcome and process efficiency and showed later solution rounds add little. They fix it with training on shortened traces, which needs labels.
2. **Underthinking.** Wang et al. [2] showed wrong answers come with far more thought switching (418% more) and tokens (225% more). This motivates our use of answer churn as a difficulty signal.
3. **Survey.** Sui et al. [3] organise efficient-reasoning methods into model-, output- and input-based approaches. Our rule is an output-based, training-free dynamic stopping method.
4. **Dynamic early exit (DEER).** Yang et al. [4] stop at "transition points" when the confidence of a trial answer is high, cutting chain-of-thought length by 19–80% while keeping or improving accuracy.
5. **Certaindex / Dynasor.** Fu et al. [5] probe intermediate answers and stop when they agree, which is the closest prior work to our consistency baseline.

Our data come from Liu's "Settled but Still Thinking" study [6], which compares label-free rules on the same traces and also reports late answer flips. Zhai et al. [7] measure step-level redundancy of 61–93% in larger models. Liu and Wang [9] study the same *answer convergence* signal and propose unsupervised and learned early-stopping rules; our consistency baselines are close to their unsupervised variant. Our contribution is a test of *difficulty-adaptive* agreement against tuned baselines, a measurement of the gap between the oracle and practical rules, and the premature-agreement analysis that explains it.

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
| Enough + cap (exploratory) | Enough's condition, **or** thinking tokens $\ge B$ | 2,304 |
| Consistency + confidence + cap (exploratory baseline) | the baseline's condition, **or** thinking tokens $\ge B$ | 576 |
| Enough, wide grid (exploratory) | as Enough, on a grid that contains consistency + confidence ($\alpha = 0$) | 2,800 |

"Best baseline" chooses from the union of the three baseline families. Enough reads every probe from the start, since it counts switches from the start; this is conservative and charges it more probe cost than consistency rules with $t_{\min} > 0$.

Enough is implemented both offline (vectorised over all traces) and as an online controller (`enough/controller.py`). A unit test checks that the two give identical stopping points on 200 random traces.

## 4.4 Evaluation protocol

For each model and family we use **5-fold cross-validation grouped by problem**, so both samples of a problem are in the same fold. On the training folds we pick the cheapest rule whose accuracy is within a tolerance (0.5 or 2 points) of full thinking. We then report its held-out accuracy and token saving. Differences between Enough and the best baseline are tested with a paired bootstrap over problems (2,000 resamples, 95% intervals). For transfer (H3), we select on three models pooled and test on the fourth.

Reproduce everything on a CPU in about five minutes: `python scripts/run_experiments.py && python scripts/make_figures.py`.

# 5. Results

## 5.1 H1: overthinking is large (supported)

| Model | Full-thinking accuracy | Thinking tokens | Thinking after settle, mean per correct trace | ... share of all thinking tokens | Oracle settle-stop saving |
|---|---|---|---|---|---|
| Qwen3-0.6B | 71.7% | 3,009 | 49.9% | 47.1% | 38.5% |
| Qwen3-1.7B | 86.4% | 3,190 | 65.2% | 61.6% | 53.1% |
| Qwen3-4B | 92.0% | 3,138 | 70.2% | 66.2% | 60.3% |
| R1-Distill-1.5B | 82.1% | 2,959 | 58.4% | 57.2% | 45.4% |

![Share of thinking after the answer settled, by difficulty](figures/fig1_settle.png)

On correct traces, half to 70% of thinking comes after the final answer has appeared and stopped changing. Within the Qwen3 family the share is higher for larger models, from 50% (0.6B) to 70% (4B). This is a correlation over three sizes of one family, measured on different sets of correct traces, so we do not claim that size causes overthinking. As predicted, the share falls with difficulty, e.g. for Qwen3-4B from 77% on MATH levels 1–2 to 45% on AIME. H1 is supported. The oracle saving ignores probe cost: a deployed rule must pay roughly 12% extra to find the settle point.

## 5.2 H2: churn-adaptive agreement does not beat the best baseline (not supported)

Held-out results, accuracy tolerance 2 points:

| Model | Consistency + confidence | Best baseline | **Enough** |
|---|---|---|---|
| Qwen3-0.6B | −1.75 pts / 15.0% | −2.03 / **26.0%** | −2.03 / 12.5% |
| Qwen3-1.7B | −2.08 / 12.3% | −2.08 / **13.9%** | −2.08 / 7.8% |
| Qwen3-4B | −1.89 / **17.9%** | −1.89 / **17.9%** | −2.17 / 15.2% |
| R1-Distill-1.5B | −1.89 / 32.0% | −1.89 / 32.0% | −1.89 / 32.2% (tie) |

Cells are held-out accuracy change and net token saving. The tolerance is applied on the training folds, so held-out accuracy drops can exceed 2 points slightly (−2.17 for Enough on Qwen3-4B against −1.89 for the baseline); the comparison is at matched *tolerance*, not exactly matched accuracy.

Paired bootstrap of Enough minus best baseline in tokens per problem: Qwen3-0.6B **+406** [+310, +506], Qwen3-1.7B **+194** [+122, +271], Qwen3-4B **+84** [+20, +150], R1-Distill −6 [−27, +15]. These intervals treat the selected rules as fixed and do not include the variance of rule selection across folds. Enough is significantly more expensive on three models and tied on one. **H2 is not supported.**

At the strict 0.5-point tolerance, held-out savings are at most 4.2% for every family on the three Qwen3 models. R1-Distill is the exception, where consistency+confidence saves 20.1% and Enough 18.1%.

![Accuracy and cost of every candidate rule](figures/fig2_frontier.png)

## 5.3 Why: premature agreement

Even the oracle saving (39–60%) is far above what label-free rules achieve (8–32%). The reason is visible in the probes:

| Model | Three agreeing probes on an answer later abandoned (% of all traces) | Three agreeing probes on a wrong answer (% of traces that end correct) |
|---|---|---|
| Qwen3-0.6B | 45.7% | 35.5% |
| Qwen3-1.7B | 35.9% | 29.7% |
| Qwen3-4B | 34.4% | 30.8% |
| R1-Distill-1.5B | 37.1% | 27.4% |

In 27–36% of the traces that end correct, the model at some point gave the same *wrong* answer three probes in a row, then recovered. Any rule based on agreement will stop on some of these. For Qwen3-4B, stopping after two agreeing probes keeps only 49.6% accuracy, against 92.0% for full thinking.

## 5.4 Where Enough does help: easy problems (post hoc)

![Held-out savings by difficulty](figures/fig3_savings_by_difficulty.png)

Splitting the 2-point results by difficulty shows the two families save tokens in different places:

| Model | Easy (GSM8K, MATH L1–2): Enough − best baseline | Hard (MATH L5, AIME): Enough − best baseline |
|---|---|---|
| Qwen3-0.6B | −49 tokens [−111, +15] | +1,770 [+1,455, +2,110] |
| Qwen3-1.7B | **−111** [−169, −52] | +1,076 [+814, +1,332] |
| Qwen3-4B | **−133** [−184, −78] | +594 [+383, +813] |
| R1-Distill-1.5B | **−53** [−71, −36] | +114 [+26, +189] |

On easy problems, which is exactly the "overthinking" case, Enough uses significantly fewer tokens than the best baseline for three of four models. On Qwen3-1.7B this costs a small but significant 0.87 points of accuracy [−1.66, −0.08]; the other models show no significant accuracy difference. On hard problems the best baseline saves far more by truncating long traces that usually fail anyway. For Qwen3-0.6B it is a fixed 4,096-token budget in 4 of 5 folds; for Qwen3-1.7B a fixed 6,144-token budget in 2 folds and consistency+confidence in 3. Enough is designed to keep thinking on those traces. Because this split was chosen after seeing the main result, treat it as a hypothesis for future work, not a confirmed finding.

## 5.5 Exploratory variant

Enough-relative requires the current answer to have survived a fraction $\rho$ of all thinking so far. It did not help: 7.0–27.9% savings at 2 points, below the best baseline on every model and below Enough on three of four. We stopped method development here, to avoid fitting the method to this benchmark.

## 5.6 Exploratory: Enough with a budget cap

Section 5.4 suggests combining the two families: Enough's churn-adaptive agreement on easy problems, plus a fixed cap $B \in \{2048, 3072, 4096, 6144\}$ that truncates long, often-failing traces. We added this rule during a later validation pass, after all other results were known, so it is exploratory. It searches Enough's full grid crossed with the four caps (2,304 rules), under the same grouped cross-validation.

| Model (2-point tolerance) | Enough | Enough + cap | Best baseline | Best baseline incl. capped cons+conf | Cap − best baseline [95% CI] | Cap − capped baseline [95% CI] |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | −2.03 / 12.5% | −1.84 / 19.2% | −2.03 / 26.0% | −1.98 / **27.6%** | +206 [+140, +275] | +254 [+196, +315] |
| Qwen3-1.7B | −2.08 / 7.8% | −2.12 / 11.4% | −2.08 / 13.9% | −2.08 / **15.5%** | +78 [+20, +134] | +129 [+93, +166] |
| Qwen3-4B | −2.17 / 15.2% | −1.65 / 10.2% | −1.89 / 17.9% | −1.79 / **21.2%** | +243 [+170, +313] | +347 [+289, +406] |
| R1-Distill-1.5B | −1.89 / 32.2% | −1.98 / 35.8% | −1.89 / 32.0% | −1.98 / **37.3%** | −111 [−186, −40] | +46 [+27, +66] |

Cells are held-out accuracy change and net token saving; the last two columns are tokens per problem.

Against the uncapped best baseline, the capped Enough rule wins on R1-Distill (−111 tokens, no significant accuracy difference: −0.09 points [−0.94, +0.75]). But that comparison is unfair: the baseline set has no cap. When we add consistency+confidence crossed with the same four caps to the baseline set, the capped baseline beats capped Enough on **every** model, including R1-Distill (+46 tokens [+27, +66] in the baseline's favour). The improvement comes from the cap, not from churn adaptivity.

## 5.7 Exploratory: a wider Enough grid

Enough's pre-specified grid does not contain the best baseline: it stops at $\tau = 0.9$, $t_{\min} = 512$, $k_0 = 4$ and $\alpha \ge 0.25$, while consistency+confidence goes up to $\tau = 0.98$, $t_{\min} = 1024$ and $k = 12$. Several selected Enough rules sit on the edge of that grid. A wider grid (2,800 rules, $k_0$ up to 12, $\alpha$ from 0, all baseline $\tau$ and $t_{\min}$ values) nests consistency+confidence. Held out at 2 points, it saves 13.0%, 14.8%, 21.2% and 32.2% (Qwen3-0.6B, 1.7B, 4B, R1-Distill). Against the best baseline that is +391 tokens [+296, +485] (worse), −30 [−83, +25] (tie), **−102** [−130, −72] (better) and −6 [−27, +15] (tie). The Qwen3-4B gain comes with a held-out accuracy change of −2.17 points against −1.89 for the baseline (difference −0.28 [−0.75, +0.19]). So part of H2's failure is an artefact of the narrow grid. With a matched grid, churn adaptivity helps on one of four models, ties on two and still loses on Qwen3-0.6B. That is weak support at best, and it was found after looking.

## 5.8 H3: transfer (mixed)

Selecting on three models and testing on the fourth at 2 points, the best baseline keeps 22.5–30.6% savings on the Qwen3 models. Its accuracy drops by 2.4–3.4 points, beyond the tolerance. Enough keeps 11.2–19.5% with drops of 2.2–3.9 points. Neither family transfers cleanly to R1-Distill: both choose rules that save nothing there (savings of −1.1% and −4.8%). H3 is only partly supported: savings transfer within the Qwen3 family, but accuracy control does not.

# 6. Discussion

**What we learned.** Overthinking in small reasoning models is large, and in our three Qwen3 sizes it is larger for larger models (H1). But the obvious label-free signal, "the answer stopped changing", is undermined by premature agreement. Models often settle briefly on a wrong answer and then correct themselves, so agreement-based rules must be conservative, and that conservatism eats most of the available saving. Making the agreement requirement depend on churn (our H2) moves savings from hard problems to easy ones but does not raise the total. On a grid that nests the baseline it helps on one model of four (§5.7).

**Practical advice.** For these models, a tuned consistency+confidence rule or a plain fixed budget gives the best overall trade-off. If the goal is specifically to avoid wasting compute on *easy* queries while protecting hard ones, a churn-adaptive rule such as Enough is a reasonable choice. A budget cap helps every rule family, but it helps the plain baseline more than Enough (§5.6): the best practical rule we found is consistency+confidence with a cap. Probes also cost about 12% overhead at a 128-token interval, so probing less often early in the trace is another cheap improvement.

**What would close the gap.** Signals that distinguish "settled" from "temporarily stuck on a wrong answer": verification-style probes, hidden-state probes, or training the model to signal its own completion, as in [1] and [4].

# 7. Limitations

* **Offline simulation.** Stopping is simulated on existing traces. In a live system, stopping changes nothing downstream, but the controller's probe prompts may differ slightly from those used to collect the data.
* **Small models and math only.** Four models up to 4B parameters, math benchmarks only. Larger models may agree prematurely less often.
* **Two samples per problem** and one sampling temperature.
* **Grading** uses `math-verify`; a different grader could change a few labels.
* **Post hoc analyses** (§5.4–§5.7) were chosen after seeing the main result. The capped and wide-grid rules were searched over larger grids (2,304 and 2,800 rules) than the others. Cross-validation protects the held-out numbers, but a larger search still has more chances to fit noise.
* **Probe-cost accounting is asymmetric.** Enough pays for every probe from the start, because it counts switches from the start; consistency rules with $t_{\min} > 0$ pay only from shortly before $t_{\min}$. This costs Enough up to about 12% of tokens. It is the honest cost of the rule as defined, but a variant that starts counting switches later could narrow the gap.
* **Multiple comparisons.** We report 4 models × 2 tolerances × several subsets and families without correction. Single intervals that barely exclude zero should be read with care.
* **No formal pre-registration** (§2).
* **The Colab notebook** (`notebooks/enough_colab_demo.ipynb`) has not been run end to end by the author; no result in this paper comes from it.

# 8. Reproducibility and AI use

All numbers come from `scripts/run_experiments.py`, which downloads the traces at a pinned commit; results are in `results/results.json` and `results/tables.md`. The data source repository has no license file, so the traces are downloaded, not redistributed. Code, analysis and drafting were done with substantial help from an AI assistant (Claude, Anthropic). The author directed the project, and every number was produced by the released scripts.

# References

[1] X. Chen et al. *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs.* arXiv:2412.21187, 2024. Published at ICML 2025 (PMLR 267) as *... On the Overthinking of Long Reasoning Models*.

[2] Y. Wang et al. *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585, 2025. Published at NeurIPS 2025 as *... On the Underthinking of Long Reasoning Models*.

[3] Y. Sui et al. *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models.* arXiv:2503.16419, 2025. TMLR.

[4] C. Yang et al. *Dynamic Early Exit in Reasoning Models.* arXiv:2504.15895, 2025. ICLR 2026.

[5] Y. Fu et al. *Efficiently Serving LLM Reasoning Programs with Certaindex.* arXiv:2412.20993, 2024 (v2: *Efficiently Scaling LLM Reasoning with Certaindex*). Published at NeurIPS 2025 as *Efficiently Scaling LLM Reasoning Programs with Certaindex*.

[6] X. Liu. *Settled but Still Thinking: when do small reasoning models think themselves out of a correct answer?* Code and data: github.com/bob0612/small-lrm-overthinking, 2026.

[7] Z. Zhai, X. You, W. Yan, X. Wang. *How Much Thinking is Enough? Quantifying and Understanding Redundancy in LLM Reasoning.* arXiv:2605.23926, 2026. Code: github.com/zhiyuanZhai20/how-much-thinking-is-enough.

[8] Hugging Face. *Math-Verify.* github.com/huggingface/Math-Verify.

[9] X. Liu, L. Wang. *Answer Convergence as a Signal for Early Stopping in Reasoning.* EMNLP 2025, pp. 17896–17907. arXiv:2506.02536.
