# Enough: launch video script

Narrated, about 85 seconds, 1920×1080. Order: problem → context → solution → results → outro.
Every number on screen and in the voiceover comes from `results/results.json` or the public trace files.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, A minor, 120 BPM, ducked under the voice.

## 1. Problem
**On screen:** a token counter races up while the model's probed answers scroll by: 24, 20, 16, then 18, 18, 18…
The timeline of that real trace (Qwen3-1.7B, GSM8K problem #0) shows that 73% of the thinking came after the answer.

> AI reasoning models think before they answer. The problem is, they don't know when to stop.
> This model found the answer at token five hundred and eighty-six. Then it kept thinking, until token two thousand, one hundred and eighty-three.
> Seventy-three percent of its thinking came after it already knew.

## 2. Context
**On screen:** four bars, one per open model: 50%, 65%, 70%, 58%. Then a real Qwen3-4B trace (GSM8K #587): 90, 90, 90, then 30.

> We measured this across eight thousand, four hundred and eighty reasoning traces from four open models.
> Half to seventy percent of all thinking happens after the answer has settled.
> But stopping early is risky. In about one trace in three, the model agrees with itself on an answer it later drops.

## 3. Solution
**On screen:** the Enough rule as code, then two lines: "Settles fast? Stop." / "Keeps changing its mind? Keep thinking."

> Meet Enough. Every hundred and twenty-eight tokens, it asks the model for its current answer.
> If the answer holds steady, it stops. If the model keeps changing its mind, Enough asks for more agreement before stopping.

## 4. Results
**On screen:** held-out token savings by difficulty (mean over four models), Enough vs the best simple rule. Then: "8–32% fewer tokens · accuracy within 2 points."

> On easy problems, Enough saves more than the best simple rule.
> On the hardest ones, it keeps thinking, and saves less.
> Overall, it cuts eight to thirty-two percent of tokens, with accuracy within two points. The paper shows exactly where it wins, and where it doesn't.

## 5. Outro
**On screen:** logo, "Paper · code · Colab. Open source.", repository URL.

> Enough. Stop thinking once the answer has settled. Paper, code and Colab are open source.
