# /brag plan: Enough

**Angle:** your AI already knew the answer, and kept talking. Every frame uses real data from the project.
**Tone:** polished with a dry edge. Dark ink background, amber-to-coral accent, Inter + JetBrains Mono (the logo's identity).
**Format:** 1920×1080, 30 fps, 22 s. Music in A minor at 120 BPM (beat = 0.5 s); every cut lands on a beat.

| # | Time | Scene | On screen |
|---|---|---|---|
| 1 | 0.0–3.5 | Hook | A token counter races up as thinking streams by. "Qwen3-1.7B found the answer at token **586**." |
| 2 | 3.5–8.0 | The waste | The real probe timeline of that trace (GSM8K #0): 24 → 20 → 16 → 18, then "18" fourteen more times up to token 2,183. The tail lights up: "**73%** of its thinking came after." |
| 3 | 8.0–12.0 | Scale | "8,480 traces · 4 open models". Bars rise: 50% / 65% / 70% / 58% "of thinking happens after the answer settles." |
| 4 | 12.0–16.0 | The catch | A real Qwen3-4B trace (GSM8K #587): "90, 90, 90" agree, then flips to "30" (correct). "1 in 3 traces agree on an answer they later drop." |
| 5 | 16.0–19.5 | Enough | The rule as code: `k0 + α · switches`. "Settles fast? Stop. Keeps changing its mind? Keep thinking." |
| 6 | 19.5–22.0 | Outro | Logo. "Paper · code · Colab. Open source." github.com/TheVaibhavKapoor/enough-llm-overthinking |

**Claims check:** every number is from results/results.json or the trace files. No claim that Enough beats the baselines overall (it doesn't); scene 5 describes what the rule does, not a win.
**Share caption:** see share-copy.txt.
