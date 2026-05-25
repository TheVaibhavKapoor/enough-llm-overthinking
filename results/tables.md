## Table 1. Overthinking under full thinking

| Model | Full-thinking accuracy | Thinking tokens | % thinking after settle (correct traces) | Oracle settle-stop saving | Premature agreement, k=3 | Agreed on a wrong answer, later correct, k=3 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 71.7% | 3009 | 50.1% | 38.5% | 45.8% | 25.5% |
| Qwen3-1.7B | 86.4% | 3190 | 65.3% | 53.2% | 35.9% | 25.8% |
| Qwen3-4B | 92.0% | 3138 | 70.3% | 60.4% | 34.3% | 28.3% |
| R1-Distill-1.5B | 82.1% | 2959 | 58.4% | 45.3% | 37.3% | 22.6% |

## Table 2a. Held-out results, 0.5-point tolerance

| Model | Family | Accuracy change (pts) | Token saving (%) |
|---|---|---|---|
| Qwen3-0.6B | Fixed budget | -0.33 | 2.3 |
| Qwen3-0.6B | Consistency | +0.00 | 0.0 |
| Qwen3-0.6B | Consistency + confidence | +0.00 | 0.0 |
| Qwen3-0.6B | Best baseline | -0.33 | 2.3 |
| Qwen3-0.6B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-0.6B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-0.6B | Enough-relative (exploratory) | +0.00 | 0.0 |
| Qwen3-1.7B | Fixed budget | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency + confidence | +0.00 | 0.0 |
| Qwen3-1.7B | Best baseline | +0.00 | 0.0 |
| Qwen3-1.7B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-1.7B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-1.7B | Enough-relative (exploratory) | +0.00 | 0.0 |
| Qwen3-4B | Fixed budget | +0.00 | 0.0 |
| Qwen3-4B | Consistency | +0.00 | 0.0 |
| Qwen3-4B | Consistency + confidence | -0.47 | 4.2 |
| Qwen3-4B | Best baseline | -0.47 | 4.2 |
| Qwen3-4B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-4B | **Enough (ours)** | +0.00 | 0.0 |
| Qwen3-4B | Enough-relative (exploratory) | -0.61 | 5.0 |
| R1-Distill-1.5B | Fixed budget | -0.47 | 5.3 |
| R1-Distill-1.5B | Consistency | +0.00 | 0.0 |
| R1-Distill-1.5B | Consistency + confidence | -0.61 | 20.2 |
| R1-Distill-1.5B | Best baseline | -0.61 | 20.2 |
| R1-Distill-1.5B | Enough, no confidence gate | +0.00 | 0.0 |
| R1-Distill-1.5B | **Enough (ours)** | -0.61 | 18.1 |
| R1-Distill-1.5B | Enough-relative (exploratory) | -0.38 | 15.7 |

## Table 2b. Held-out results, 2-point tolerance

| Model | Family | Accuracy change (pts) | Token saving (%) |
|---|---|---|---|
| Qwen3-0.6B | Fixed budget | -1.70 | 23.7 |
| Qwen3-0.6B | Consistency | +0.00 | 0.0 |
| Qwen3-0.6B | Consistency + confidence | -1.75 | 15.0 |
| Qwen3-0.6B | Best baseline | -2.03 | 26.0 |
| Qwen3-0.6B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-0.6B | **Enough (ours)** | -2.03 | 12.6 |
| Qwen3-0.6B | Enough-relative (exploratory) | -1.93 | 9.2 |
| Qwen3-1.7B | Fixed budget | -0.80 | 9.6 |
| Qwen3-1.7B | Consistency | +0.00 | 0.0 |
| Qwen3-1.7B | Consistency + confidence | -2.08 | 12.3 |
| Qwen3-1.7B | Best baseline | -2.08 | 13.9 |
| Qwen3-1.7B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-1.7B | **Enough (ours)** | -2.08 | 7.8 |
| Qwen3-1.7B | Enough-relative (exploratory) | -1.84 | 7.0 |
| Qwen3-4B | Fixed budget | -0.94 | 8.4 |
| Qwen3-4B | Consistency | +0.00 | 0.0 |
| Qwen3-4B | Consistency + confidence | -1.89 | 17.9 |
| Qwen3-4B | Best baseline | -1.89 | 17.9 |
| Qwen3-4B | Enough, no confidence gate | +0.00 | 0.0 |
| Qwen3-4B | **Enough (ours)** | -2.17 | 15.2 |
| Qwen3-4B | Enough-relative (exploratory) | -1.89 | 13.8 |
| R1-Distill-1.5B | Fixed budget | -1.23 | 24.0 |
| R1-Distill-1.5B | Consistency | -1.46 | 14.2 |
| R1-Distill-1.5B | Consistency + confidence | -1.89 | 32.0 |
| R1-Distill-1.5B | Best baseline | -1.89 | 32.0 |
| R1-Distill-1.5B | Enough, no confidence gate | +0.00 | 0.0 |
| R1-Distill-1.5B | **Enough (ours)** | -1.89 | 32.2 |
| R1-Distill-1.5B | Enough-relative (exploratory) | -1.84 | 27.8 |

## Table 3. Enough minus best baseline, paired bootstrap over problems

| Model | Tolerance | Token difference vs best baseline (95% CI) | Accuracy difference, pts (95% CI) |
|---|---|---|---|
| Qwen3-0.6B | 0.5pt | +68 [+49, +90] | +0.33 [+0.05, +0.61] |
| Qwen3-1.7B | 0.5pt | +0 [+0, +0] | +0.00 [+0.00, +0.00] |
| Qwen3-4B | 0.5pt | +132 [+73, +193] | +0.47 [+0.09, +0.94] |
| R1-Distill-1.5B | 0.5pt | +60 [+40, +81] | +0.00 [-0.42, +0.38] |
| Qwen3-0.6B | 2pt | +405 [+308, +503] | +0.00 [-1.04, +0.94] |
| Qwen3-1.7B | 2pt | +192 [+119, +269] | +0.00 [-0.80, +0.80] |
| Qwen3-4B | 2pt | +84 [+20, +150] | -0.28 [-1.08, +0.57] |
| R1-Distill-1.5B | 2pt | -5 [-26, +16] | +0.00 [-0.57, +0.57] |
| Qwen3-0.6B | 2pt, easy problems only | -51 [-112, +13] | -0.79 [-1.74, +0.16] |
| Qwen3-1.7B | 2pt, easy problems only | -114 [-172, -55] | -0.87 [-1.66, -0.08] |
| Qwen3-4B | 2pt, easy problems only | -133 [-184, -78] | -0.32 [-1.11, +0.39] |
| R1-Distill-1.5B | 2pt, easy problems only | -53 [-71, -36] | -0.16 [-0.71, +0.39] |
| Qwen3-0.6B | 2pt, hard problems only | +1767 [+1451, +2107] | +2.06 [-1.29, +5.41] |
| Qwen3-1.7B | 2pt, hard problems only | +1075 [+814, +1331] | +2.06 [-0.26, +4.38] |
| Qwen3-4B | 2pt, hard problems only | +595 [+384, +814] | +0.77 [-1.80, +3.35] |
| R1-Distill-1.5B | 2pt, hard problems only | +115 [+27, +189] | +0.52 [-0.77, +1.80] |

## Table 4. Leave-one-model-out transfer

| Held-out model | Tolerance | Best baseline: acc change / saving | Enough: acc change / saving |
|---|---|---|---|
| Qwen3-0.6B | 0.5pt | -1.13 / 8.8% | +0.00 / 0.0% |
| Qwen3-1.7B | 0.5pt | -0.75 / -1.3% | +0.00 / 0.0% |
| Qwen3-4B | 0.5pt | +0.00 / 0.0% | +0.00 / 0.0% |
| R1-Distill-1.5B | 0.5pt | +0.00 / 0.0% | +0.00 / 0.0% |
| Qwen3-0.6B | 2pt | -3.44 / 22.5% | -3.92 / 19.5% |
| Qwen3-1.7B | 2pt | -2.41 / 22.7% | -3.40 / 11.3% |
| Qwen3-4B | 2pt | -2.83 / 30.6% | -2.17 / 16.1% |
| R1-Distill-1.5B | 2pt | +0.33 / -1.1% | +0.28 / -4.8% |
