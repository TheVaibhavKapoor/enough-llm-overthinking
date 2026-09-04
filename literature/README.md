# Literature Review: Overthinking and Early Stopping in Reasoning Models

This note reviews five papers that frame the "Enough" project. Our project studies when a reasoning model can stop thinking: we run an offline study of label-free early-stopping rules on public reasoning traces. In those traces the model's answer is probed about every 128 thinking tokens. Our new rule changes how much answer agreement it requires based on an online difficulty signal: how often the probed answer has changed (churn, or switches) so far. Easy problems stop early. Hard problems keep thinking.

**How the facts were checked.** Titles, authors, years, arXiv IDs and numbers were checked with web search results (December 2026). The arXiv site itself could not be reached from this environment, so no PDF was read directly. Any figure that could not be confirmed is marked "(unverified)". Several of these papers have more than one arXiv version with different titles or numbers; this is noted where it matters.

---

## 1. Chen et al. (2024): Overthinking in o1-like models

**Citation.** Xingyu Chen, Jiahao Xu, Tian Liang, Zhiwei He, et al. *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs.* arXiv:2412.21187, December 2024 (v2 February 2025). Published at ICML 2025 (PMLR vol. 267) as *"... On the Overthinking of Long Reasoning Models."* https://arxiv.org/abs/2412.21187
(Only the first author is confirmed. The co-authors after Xingyu Chen are listed from memory and are unverified; the listing shows 14 authors.)

**Summary.** This is the paper that named and measured "overthinking". It shows that o1-style models such as QwQ-32B-Preview and DeepSeek-R1 spend far more tokens than ordinary models, even on trivial questions like "what is 2+3?". Most of the extra tokens go into extra solution rounds that repeat or re-check an answer the model already reached. The authors propose efficiency metrics that measure how much of a response actually helps, and they use self-training to teach the model to give shorter responses without losing accuracy.

**Key findings.**
- On "2+3", o1-like models used 1,953% more tokens than conventional models.
- Models usually produce 2 to 4 solution rounds per problem. The first solution is usually already correct: the ICML slides say more than 85% of the time, and a third-party summary says over 92% of cases where the final answer is correct. The two figures differ, so treat the exact value as unverified.
- Later rounds add little accuracy and little new reasoning (low diversity). Overthinking is worse on easier problems.
- For QwQ-32B-Preview, outcome efficiency ranges from 41.9% (easy problems) to 52.3% (hard problems), and process efficiency from 66.5% to 71.2% (from a search summary; unverified against the paper).
- Self-training cut generated tokens by 48.6% on MATH500 (QwQ-32B-Preview) while keeping accuracy. A third-party summary gives 44.8% across several math benchmarks (unverified).

**Method.** The paper splits a response into solution rounds and defines two metrics. Outcome efficiency asks how many tokens were needed to first reach the correct answer. Process efficiency asks how much of the response brings new reasoning. For mitigation, they build shorter training targets (for example "First-Correct Solutions", which keeps only up to the first correct round, plus a variant that keeps one reflection round) and train with preference methods such as SimPO.

**Limitations.** The fix needs training and correct-answer labels to build the short targets. The metrics also need ground truth, so they cannot be used to stop a model at inference time. Experiments are mostly on math benchmarks and a few models.

**How it relates to our work.** This paper supplies the main evidence behind our premise: the answer is often settled early and the rest is re-checking. Its "first correct round" is close to our offline oracle (the earliest probe after which the answer is right). We differ in that our rules are label-free and need no training: they decide when to stop using only the probed answers.

---

## 2. Wang et al. (2025): Underthinking

**Citation.** Yue Wang et al. (14 authors). *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585, January 2025 (v2 February 2025). Presented at NeurIPS 2025 as *"... On the Underthinking of Long Reasoning Models."* https://arxiv.org/abs/2501.18585

**Summary.** This is the counterpart to overthinking. On hard problems, o1-style models often jump between lines of reasoning and drop promising ones before following them through. The authors call this underthinking. They show that wrong answers come with much more switching and many more tokens than right answers. They propose a decoding-time fix, the thought switching penalty (TIP), which makes the model less likely to start a new line of thought.

**Key findings.**
- Tested on MATH500, GPQA Diamond and AIME2024 with QwQ-32B-Preview and DeepSeek-R1-671B.
- Incorrect responses used 225% more tokens and switched thoughts 418% more often than correct responses.
- With TIP on AIME2024, DeepSeek-R1's thought-switching tokens fell from 13.8 to 5.7, and accuracy improved over vanilla decoding (the exact accuracy gains were not confirmed by search; unverified).
- v2 reports that TIP also helps in best-of-N settings such as self-consistency and Laconic Decoding.

**Method.** The authors detect thought switches from marker words (such as "Alternatively") and measure how many tokens were spent on each thought before switching. They also define an underthinking score for wrong answers. TIP lowers the logits of switch-marker tokens for a set window, with no fine-tuning.

**Limitations.** Switches are found with surface marker words, which is a rough proxy. TIP has hyperparameters (penalty strength and duration) that need tuning. It changes decoding, so it cannot be applied to existing traces. The work is mostly on math and science question answering.

**How it relates to our work.** This paper supports our difficulty signal directly. If frequent switching goes with hard or failed problems, then a trace whose probed answer keeps changing should not stop early. Our signal is answer churn between probes, not switch words in the text, but the idea is the same: instability means "keep thinking". It also warns that stopping is not always the right fix: on high-churn traces extra thinking may still not help.

---

## 3. Sui et al. (2025): Survey of efficient reasoning

**Citation.** Yang Sui et al. *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models.* arXiv:2503.16419, March 2025 (v4 August 2025). Transactions on Machine Learning Research (TMLR), 2025. https://arxiv.org/abs/2503.16419

**Summary.** This survey maps the fast-growing work on making reasoning models think less. It treats overthinking in models such as o1 and DeepSeek-R1 as a cost and latency problem. It sorts methods into three groups: changing the model (for example RL with length rewards, or fine-tuning on short chains), changing the reasoning output at inference time (for example dynamic early stopping or compressing reasoning into latent form), and changing the input prompt (for example prompts that set a length budget or routing by difficulty). It also covers efficient training data, small reasoning models, and evaluation.

**Key findings.** As a survey it has no headline experimental numbers. Its main contribution is the taxonomy and a maintained paper list (github.com/Eclipsess/Awesome-Efficient-Reasoning-LLMs).

**Method.** Literature review and taxonomy.

**Limitations.** The field moves very fast, so any snapshot dates quickly. The survey compares methods as reported by their authors, on different models and benchmarks, not on one shared test.

**How it relates to our work.** Our rules fall in the "reasoning output-based, dynamic at inference time" group. The survey also lists difficulty-aware approaches (budgets or routing by problem difficulty), which usually estimate difficulty before reasoning starts. Our rule estimates difficulty during reasoning, from the trace itself. We can use the taxonomy to place "Enough" in the paper's related-work section.

---

## 4. Yang et al. (2025): DEER, Dynamic Early Exit in Reasoning Models

**Citation.** Chenxu Yang et al. *Dynamic Early Exit in Reasoning Models.* arXiv:2504.15895, April 2025 (v3 September 2025). ICLR 2026. https://arxiv.org/abs/2504.15895
(ID 2504.15895 confirmed. v1 lists Chenxu Yang and 7 co-authors; the later version's author list differs.)

**Summary.** DEER is a training-free way to let a reasoning model cut its own chain of thought short. At natural transition points in the reasoning (such as the word "Wait"), it pauses, asks the model for a trial answer, and measures the model's confidence in that answer. If confidence is high enough, the model stops thinking and gives the answer. Otherwise it keeps going. The authors report that this both shortens reasoning and slightly raises accuracy, because it avoids overthinking past a correct answer.

**Key findings.**
- About 75% of samples contain a point where exiting early still gives a correct answer. On MATH-500, 60.8% of correctly answered samples stay correct when exiting after only 20% of the reasoning steps.
- v1 (April 2025): on MATH-500, AMC 2023, GPQA Diamond and AIME 2024 with DeepSeek-series models, CoT length cut by about 31% to 43% and accuracy up 1.7% to 5.7%.
- v3 / ICLR 2026: across 10 benchmarks and 11 reasoning models, length cut by 19.1% to 80.1% on average and accuracy up 0.3% to 5.0%.
- The numbers differ by version; cite the version used.

**Method.** (1) Watch for reasoning transition points (for example "Wait" tokens; later versions also use entropy-based signals). (2) Insert an answer-inducing prompt to get a trial answer. (3) Score confidence from the token probabilities of the trial answer and exit if it passes a threshold. A later variant, DEER-Pro, draws several trial answers in parallel and combines them to calibrate confidence.

**Limitations.** It needs access to token probabilities (logits), which many APIs and public trace datasets do not provide. It uses one fixed confidence threshold for all problems. Each check costs extra decoding at run time. Results depend on how well the model's confidence is calibrated.

**How it relates to our work.** DEER is the closest method in spirit: probe for an answer mid-reasoning, then decide whether to stop. Our rules use the probed answers (agreement and churn) plus, like DEER, a confidence gate on the probed answer's probability. The gate matters: without it, Enough saves nothing at the 2-point tolerance (the `enough_noconf` ablation), so Enough is not logit-free in practice. DEER's threshold is fixed per run. Ours adapts the required agreement to how unstable the answer has been so far.

---

## 5. Fu et al. (2024): Dynasor and Certaindex

**Citation.** Yichao Fu et al. *Efficiently Serving LLM Reasoning Programs with Certaindex.* arXiv:2412.20993, December 2024. v2 (May 2025) is retitled *Efficiently Scaling LLM Reasoning with Certaindex*; NeurIPS 2025 poster as *Efficiently Scaling LLM Reasoning Programs with Certaindex.* https://arxiv.org/abs/2412.20993
Related workshop paper: *Reasoning Without Self-Doubt: More Efficient Chain-of-Thought Through Certainty Probing* (ICLR 2025 workshop), which describes Dynasor-CoT.
(ID 2412.20993 confirmed. The given title matches v1; the current version uses the newer title.)

**Summary.** The paper builds Dynasor, a serving system that gives more compute to reasoning queries that need it and less to those that do not. Its key signal is "certaindex", a measure of how certain the model is about its answer as reasoning goes on. When certaindex shows the answer has settled, further compute is unlikely to change the result, so the system can stop or move compute elsewhere. For single long chains of thought (Dynasor-CoT), certainty comes from "probe-in-the-middle": the system pauses at intervals, asks the model for its current answer, and stops once these answers stay the same over several probes in a row.

**Key findings.**
- Dynasor (serving system): up to 50% compute saved in batch processing, and 3.3x higher query rate or 4.7x tighter latency targets in online serving, with no accuracy drop.
- Dynasor-CoT: up to 29% fewer tokens with no accuracy loss on AMC23, AIME24 and MATH500, without training and without adding latency to the main reasoning path.
- On AMC23, models often reach the correct answer early (median about 830 tokens) but keep generating (median about 2.7K tokens), which the authors call self-doubt.

**Method.** Probe-in-the-middle: at fixed intervals, append a short prompt that forces the model to output its current answer. Early exit: stop if the probed answer is the same across N consecutive probes (N is a tunable setting). Validation: do not exit if the probed answer contains hesitation words such as "wait". In the full system, certaindex also covers other reasoning programs (for example self-consistency and tree search), and a scheduler in SGLang uses it to allocate compute. The exact probe interval used in the paper was not confirmed by search (unverified).

**Limitations.** The consistency rule uses one fixed N for all problems, so it treats easy and hard problems the same. Probing adds some extra compute. Gains are reported mostly on math with short, checkable answers.

**How it relates to our work.** This is our direct baseline. Our traces use the same probing idea (an answer every ~128 tokens), and "stop after N matching probes" is the fixed-agreement rule we compare against. Our contribution is to make N depend on the trace: few required agreements when the answer has been stable, more when it has switched often.

---

## Briefly related

- **Liu Xuanzhi, "Settled but Still Thinking"** (github.com/bob0612/small-lrm-overthinking, 2026). Studies overthinking in small reasoning models and released the probed reasoning traces that "Enough" uses as its data.
- **Zhai et al., "How Much Thinking is Enough?"** (github.com/zhiyuanZhai20/how-much-thinking-is-enough, 2026). A closely related 2026 project on how much reasoning a model needs before its answer is settled. We should compare our framing and results with it.

(Neither repository could be opened from this environment; these descriptions are based on the project brief and are unverified.)

---

## Further related work
- **Liu & Wang, "Answer Convergence as a Signal for Early Stopping in Reasoning"** (EMNLP 2025, arXiv:2506.02536). Measures how early the answer converges and proposes an unsupervised answer-consistency stop, a think-token adjustment and a learned stop from hidden states. Very close to our consistency baselines.
- **Zhai et al., "How Much Thinking is Enough?"** (arXiv:2605.23926, 2026). Step-level redundancy of 61–93% in larger reasoning models.
- **s1 budget forcing** (Muennighoff et al., EMNLP 2025) controls thinking length with a fixed budget, the same family as our fixed-budget baseline.

## Gap we address

Prior work shows that answers often settle long before the model stops thinking (Chen et al.; Fu et al.; Yang et al.), and that unstable, switching reasoning goes with hard or failed problems (Wang et al.). But the stopping rules in use apply the same bar to every problem: a fixed number of agreeing probes (Dynasor-CoT) or a fixed confidence threshold (DEER). Methods that adapt to difficulty usually estimate it before reasoning begins or need training (Sui et al.).

"Enough" fills this gap with a stopping rule that:
1. needs no labels and no training, only the probed answers and their probabilities;
2. adapts during reasoning, using answer churn so far as a live difficulty signal, so easy problems stop sooner and hard ones keep thinking;
3. is tested offline on public traces, so different rules can be compared fairly on the same data at no extra generation cost.

---

## BibTeX

```bibtex
@article{chen2024overthinking,
  title   = {Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs},
  author  = {Chen, Xingyu and others},
  journal = {arXiv preprint arXiv:2412.21187},
  year    = {2024},
  url     = {https://arxiv.org/abs/2412.21187},
  note    = {ICML 2025 as "On the Overthinking of Long Reasoning Models"}
}

@article{wang2025underthinking,
  title   = {Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs},
  author  = {Wang, Yue and others},
  journal = {arXiv preprint arXiv:2501.18585},
  year    = {2025},
  url     = {https://arxiv.org/abs/2501.18585},
  note    = {NeurIPS 2025 as "On the Underthinking of Long Reasoning Models"}
}

@article{sui2025stop,
  title   = {Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models},
  author  = {Sui, Yang and others},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  note    = {arXiv:2503.16419},
  url     = {https://arxiv.org/abs/2503.16419}
}

@article{yang2025deer,
  title   = {Dynamic Early Exit in Reasoning Models},
  author  = {Yang, Chenxu and others},
  journal = {arXiv preprint arXiv:2504.15895},
  year    = {2025},
  url     = {https://arxiv.org/abs/2504.15895},
  note    = {ICLR 2026}
}

@article{fu2024certaindex,
  title   = {Efficiently Serving LLM Reasoning Programs with Certaindex},
  author  = {Fu, Yichao and others},
  journal = {arXiv preprint arXiv:2412.20993},
  year    = {2024},
  url     = {https://arxiv.org/abs/2412.20993},
  note    = {v2 retitled "Efficiently Scaling LLM Reasoning with Certaindex"; NeurIPS 2025}
}
```
