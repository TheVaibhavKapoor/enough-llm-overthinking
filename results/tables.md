## Table 1. Overthinking under full thinking

| Model | Full-thinking accuracy | Thinking tokens | % thinking after settle (mean per correct trace / token-weighted) | Oracle settle-stop saving | Premature agreement, k=3 | Agreed on a wrong answer, later correct, k=3 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 71.7% | 3009 | 49.9% / 47.1% | 38.5% | 45.7% | 25.4% of all / 35.5% of correct |
| Qwen3-1.7B | 86.4% | 3190 | 65.2% / 61.6% | 53.1% | 35.9% | 25.7% of all / 29.7% of correct |
| Qwen3-4B | 92.0% | 3138 | 70.2% / 66.2% | 60.3% | 34.4% | 28.3% of all / 30.8% of correct |
| R1-Distill-1.5B | 82.1% | 2959 | 58.4% / 57.2% | 45.4% | 37.1% | 22.5% of all / 27.4% of correct |

## Table 2a. Held-out results, 0.5-point tolerance

| Model | Family | Accuracy change (pts) | Token saving (%) |
|---|---|---|---|
| Qwen3-0.6B | Fixed budget | -0.52 | 4.2 |
| Qwen3-0.6B | Consistency | +0.00 | 0.0 |
| Qwen3-0.6B | Consistency + confidence | +0.00 | 0.0 |
| Qwen3-0.6B | Best baseline | -0.52 | 4.2 |
| Qwen3-0.6B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-0.6B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-0.6B | Enough-relative (exploratory) | +0.00 | 0.0 |
| Qwen3-0.6B | Enough + cap (exploratory) | +0.00 | 0.0 |
| Qwen3-0.6B | Best baseline incl. capped cons+conf (exploratory) | -0.52 | 4.2 |
| Qwen3-0.6B | Enough, wide grid (exploratory) | +0.00 | 0.0 |
| Qwen3-1.7B | Fixed budget | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency + confidence | +0.00 | 0.0 |
| Qwen3-1.7B | Best baseline | +0.00 | 0.0 |
| Qwen3-1.7B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-1.7B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-1.7B | Enough-relative (exploratory) | +0.00 | 0.0 |
| Qwen3-1.7B | Enough + cap (exploratory) | +0.00 | 0.0 |
| Qwen3-1.7B | Best baseline incl. capped cons+conf (exploratory) | +0.00 | 0.0 |
| Qwen3-1.7B | Enough, wide grid (exploratory) | +0.00 | 0.0 |
| Qwen3-4B | Fixed budget | +0.00 | 0.0 |
| Qwen3-4B | Consistency | +0.00 | 0.0 |
| Qwen3-4B | Consistency + confidence | -0.47 | 4.2 |
| Qwen3-4B | Best baseline | -0.47 | 4.2 |
| Qwen3-4B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-4B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-4B | Enough-relative (exploratory) | -0.61 | 4.9 |
| Qwen3-4B | Enough + cap (exploratory) | +0.00 | 0.0 |
| Qwen3-4B | Best baseline incl. capped cons+conf (exploratory) | -0.47 | 4.2 |
| Qwen3-4B | Enough, wide grid (exploratory) | -0.66 | 7.3 |
| R1-Distill-1.5B | Fixed budget | -0.47 | 5.3 |
| R1-Distill-1.5B | Consistency | +0.00 | 0.0 |
| R1-Distill-1.5B | Consistency + confidence | -0.61 | 20.1 |
| R1-Distill-1.5B | Best baseline | -0.61 | 20.1 |
| R1-Distill-1.5B | Enough, no confidence gate | +0.00 | 0.0 |
| R1-Distill-1.5B | **Enough (ours)** | -0.61 | 18.1 |
| R1-Distill-1.5B | Enough-relative (exploratory) | -0.38 | 15.7 |
| R1-Distill-1.5B | Enough + cap (exploratory) | -0.52 | 19.9 |
| R1-Distill-1.5B | Best baseline incl. capped cons+conf (exploratory) | -0.75 | 21.6 |
| R1-Distill-1.5B | Enough, wide grid (exploratory) | -0.75 | 19.2 |

## Table 2b. Held-out results, 2-point tolerance

| Model | Family | Accuracy change (pts) | Token saving (%) |
|---|---|---|---|
| Qwen3-0.6B | Fixed budget | -1.70 | 23.7 |
| Qwen3-0.6B | Consistency | +0.00 | 0.0 |
| Qwen3-0.6B | Consistency + confidence | -1.75 | 15.0 |
| Qwen3-0.6B | Best baseline | -2.03 | 26.0 |
| Qwen3-0.6B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-0.6B | **Enough (ours)** | -2.03 | 12.5 |
| Qwen3-0.6B | Enough-relative (exploratory) | -1.93 | 9.2 |
| Qwen3-0.6B | Enough + cap (exploratory) | -1.84 | 19.2 |
| Qwen3-0.6B | Best baseline incl. capped cons+conf (exploratory) | -1.98 | 27.6 |
| Qwen3-0.6B | Enough, wide grid (exploratory) | -2.17 | 13.0 |
| Qwen3-1.7B | Fixed budget | -0.80 | 9.6 |
| Qwen3-1.7B | Consistency | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency + confidence | -2.08 | 12.3 |
| Qwen3-1.7B | Best baseline | -2.08 | 13.9 |
| Qwen3-1.7B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-1.7B | **Enough (ours)** | -2.08 | 7.8 |
| Qwen3-1.7B | Enough-relative (exploratory) | -1.84 | 7.0 |
| Qwen3-1.7B | Enough + cap (exploratory) | -2.12 | 11.4 |
| Qwen3-1.7B | Best baseline incl. capped cons+conf (exploratory) | -2.08 | 15.5 |
| Qwen3-1.7B | Enough, wide grid (exploratory) | -2.22 | 14.8 |
| Qwen3-4B | Fixed budget | -0.94 | 8.4 |
| Qwen3-4B | Consistency | +0.00 | 0.0 |
| Qwen3-4B | Consistency + confidence | -1.89 | 17.9 |
| Qwen3-4B | Best baseline | -1.89 | 17.9 |
| Qwen3-4B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-4B | **Enough (ours)** | -2.17 | 15.2 |
| Qwen3-4B | Enough-relative (exploratory) | -1.89 | 13.8 |
| Qwen3-4B | Enough + cap (exploratory) | -1.65 | 10.2 |
| Qwen3-4B | Best baseline incl. capped cons+conf (exploratory) | -1.79 | 21.2 |
| Qwen3-4B | Enough, wide grid (exploratory) | -2.17 | 21.2 |
| R1-Distill-1.5B | Fixed budget | -1.23 | 24.0 |
| R1-Distill-1.5B | Consistency | -1.46 | 14.2 |
| R1-Distill-1.5B | Consistency + confidence | -1.89 | 32.0 |
| R1-Distill-1.5B | Best baseline | -1.89 | 32.0 |
| R1-Distill-1.5B | Enough, no confidence gate | +0.00 | 0.0 |
| R1-Distill-1.5B | **Enough (ours)** | -1.89 | 32.2 |
| R1-Distill-1.5B | Enough-relative (exploratory) | -1.84 | 27.9 |
| R1-Distill-1.5B | Enough + cap (exploratory) | -1.98 | 35.8 |
| R1-Distill-1.5B | Best baseline incl. capped cons+conf (exploratory) | -1.98 | 37.3 |
| R1-Distill-1.5B | Enough, wide grid (exploratory) | -1.89 | 32.2 |

## Table 3. Enough minus best baseline, paired bootstrap over problems

| Model | Tolerance | Token difference vs best baseline (95% CI) | Accuracy difference, pts (95% CI) |
|---|---|---|---|
| Qwen3-0.6B | 0.5pt | +127 [+100, +154] | +0.52 [+0.14, +0.90] |
| Qwen3-1.7B | 0.5pt | +0 [+0, +0] | +0.00 [+0.00, +0.00] |
| Qwen3-4B | 0.5pt | +132 [+73, +193] | +0.47 [+0.09, +0.94] |
| R1-Distill-1.5B | 0.5pt | +60 [+40, +82] | +0.00 [-0.42, +0.38] |
| Qwen3-0.6B | 2pt | +406 [+310, +506] | +0.00 [-1.04, +0.94] |
| Qwen3-1.7B | 2pt | +194 [+122, +271] | +0.00 [-0.80, +0.80] |
| Qwen3-4B | 2pt | +84 [+20, +150] | -0.28 [-1.08, +0.57] |
| R1-Distill-1.5B | 2pt | -6 [-27, +15] | +0.00 [-0.57, +0.57] |
| Qwen3-0.6B | 2pt, easy problems only | -49 [-111, +15] | -0.79 [-1.74, +0.16] |
| Qwen3-1.7B | 2pt, easy problems only | -111 [-169, -52] | -0.87 [-1.66, -0.08] |
| Qwen3-4B | 2pt, easy problems only | -133 [-184, -78] | -0.32 [-1.11, +0.39] |
| R1-Distill-1.5B | 2pt, easy problems only | -53 [-71, -36] | -0.16 [-0.71, +0.39] |
| Qwen3-0.6B | 2pt, hard problems only | +1770 [+1455, +2110] | +2.06 [-1.29, +5.41] |
| Qwen3-1.7B | 2pt, hard problems only | +1076 [+814, +1332] | +2.06 [-0.26, +4.38] |
| Qwen3-4B | 2pt, hard problems only | +594 [+383, +813] | +0.77 [-1.80, +3.35] |
| R1-Distill-1.5B | 2pt, hard problems only | +114 [+26, +189] | +0.52 [-0.77, +1.80] |
| Qwen3-0.6B | 2pt, exploratory: Enough + cap minus best baseline | +206 [+140, +275] | +0.19 [-0.66, +0.99] |
| Qwen3-1.7B | 2pt, exploratory: Enough + cap minus best baseline | +78 [+20, +134] | -0.05 [-0.66, +0.57] |
| Qwen3-4B | 2pt, exploratory: Enough + cap minus best baseline | +243 [+170, +313] | +0.24 [-0.52, +1.04] |
| R1-Distill-1.5B | 2pt, exploratory: Enough + cap minus best baseline | -111 [-186, -40] | -0.09 [-0.94, +0.75] |
| Qwen3-0.6B | 2pt, exploratory: Enough + cap minus capped best baseline | +254 [+196, +315] | +0.14 [-0.66, +0.90] |
| Qwen3-1.7B | 2pt, exploratory: Enough + cap minus capped best baseline | +129 [+93, +166] | -0.05 [-0.52, +0.42] |
| Qwen3-4B | 2pt, exploratory: Enough + cap minus capped best baseline | +347 [+289, +406] | +0.14 [-0.47, +0.75] |
| R1-Distill-1.5B | 2pt, exploratory: Enough + cap minus capped best baseline | +46 [+27, +66] | +0.00 [-0.47, +0.47] |
| Qwen3-0.6B | 2pt, exploratory: Enough (wide grid) minus best baseline | +391 [+296, +485] | -0.14 [-1.13, +0.80] |
| Qwen3-1.7B | 2pt, exploratory: Enough (wide grid) minus best baseline | -30 [-83, +25] | -0.14 [-0.75, +0.47] |
| Qwen3-4B | 2pt, exploratory: Enough (wide grid) minus best baseline | -102 [-130, -72] | -0.28 [-0.75, +0.19] |
| R1-Distill-1.5B | 2pt, exploratory: Enough (wide grid) minus best baseline | -6 [-27, +15] | +0.00 [-0.57, +0.57] |

## Table 4. Leave-one-model-out transfer

| Held-out model | Tolerance | Best baseline: acc change / saving | Enough: acc change / saving |
|---|---|---|---|
| Qwen3-0.6B | 0.5pt | -1.13 / 8.8% | +0.00 / 0.0% |
| Qwen3-1.7B | 0.5pt | -0.75 / -1.3% | +0.00 / 0.0% |
| Qwen3-4B | 0.5pt | +0.00 / 0.0% | +0.00 / 0.0% |
| R1-Distill-1.5B | 0.5pt | +0.00 / 0.0% | +0.00 / 0.0% |
| Qwen3-0.6B | 2pt | -3.44 / 22.5% | -3.92 / 19.5% |
| Qwen3-1.7B | 2pt | -2.41 / 22.7% | -3.35 / 11.2% |
| Qwen3-4B | 2pt | -2.83 / 30.6% | -2.17 / 16.1% |
| R1-Distill-1.5B | 2pt | +0.33 / -1.1% | +0.28 / -4.8% |
