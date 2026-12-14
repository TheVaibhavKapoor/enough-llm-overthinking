"""Budgeted thinking for a local reasoning model: the best practical rule from the paper, ready to use.

The rule is consistency + confidence + a token cap (paper §5.6). Every CHUNK thinking tokens,
force the model to box its current answer, and stop thinking when

    the last k probes agree  and  the probed answer's probability >= tau  and  thinking >= tmin,
    or thinking >= cap.

Then close the thinking block and let the model write its answer. Presets are the rules most often
chosen by cross-validation in the paper (2-point accuracy tolerance, held out):

    preset            rule                                        held-out saving / accuracy change
    qwen3-0.6b        cap 4096 only                               27.6% / -1.98 pts
    qwen3-1.7b        k=3, tau=0.9, tmin=1024, cap 6144           15.5% / -2.08 pts
    qwen3-4b          k=2, tau=0.9, tmin=1024, cap 6144           21.2% / -1.79 pts
    r1-distill-1.5b   k=3, tau=0.7, tmin=512,  cap 4096           37.3% / -1.98 pts
    default           k=3, tau=0.9, tmin=1024, cap 6144           (a conservative middle; not tuned)

These numbers come from math benchmarks (GSM8K, MATH-500, AIME) on these four models. For another model or
task, treat the preset as a starting point and check accuracy on a few dozen of your own problems.

Works with any server that speaks the OpenAI *completions* API (vLLM, SGLang, llama.cpp's server, Ollama),
with only the standard library:

    python -m enough.budget --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B --preset qwen3-4b \\
        "What is the sum of the first 50 odd numbers?"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request
from dataclasses import dataclass, field

from .controller import EnoughController

CHUNK = 128
PROBE = "\n</think>\n\nThe final answer is \\boxed{"
CLOSE = "\n</think>\n\n"


@dataclass(frozen=True)
class Rule:
    k: int | None = 3          # agreeing probes required (None = no probing, cap only)
    tau: float = 0.9           # minimum probability of the probed answer
    tmin: int = 1024           # never stop on agreement before this many thinking tokens
    cap: int = 6144            # always stop at this many thinking tokens


PRESETS = {
    "qwen3-0.6b": Rule(k=None, cap=4096),
    "qwen3-1.7b": Rule(k=3, tau=0.9, tmin=1024, cap=6144),
    "qwen3-4b": Rule(k=2, tau=0.9, tmin=1024, cap=6144),
    "r1-distill-1.5b": Rule(k=3, tau=0.7, tmin=512, cap=4096),
    "default": Rule(),
}


def qwen_prompt(question: str) -> str:
    """Qwen3 / R1-Distill chat format, opened at the start of the thinking block."""
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"


class Client:
    """Minimal OpenAI-compatible /completions client."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 600):
        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.timeout = model, timeout
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    def complete(self, prompt: str, max_tokens: int, stop=None, logprobs: bool = False) -> dict:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if stop:
            body["stop"] = stop
        if logprobs:
            body["logprobs"] = 1
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        ch = out["choices"][0]
        info = ch.get("logprobs") or {}
        lp, toks = info.get("token_logprobs") or [], info.get("tokens") or []
        usage = out.get("usage") or {}
        return {"text": ch["text"], "tokens": usage.get("completion_tokens", len(lp)), "finish": ch.get("finish_reason"),
                "logprobs": lp, "token_texts": toks, "prompt_tokens": usage.get("prompt_tokens")}


def answer_prob(token_texts: list[str], logprobs: list[float], answer: str) -> float:
    """Joint probability of the tokens that spell the answer (up to the token that reaches its last character)."""
    total, text = 0.0, ""
    for t, lp in zip(token_texts, logprobs):
        total += lp if lp is not None else 0.0
        text += t
        if len(text.strip()) >= len(answer):
            return math.exp(total)
    return math.exp(total) if token_texts else 0.0


def _answer(text: str) -> str | None:
    """Content of the probe's box: everything up to the matching closing brace."""
    depth = 0
    for i, c in enumerate(text):
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return text[:i].strip() or None
            depth -= 1
    return None


@dataclass
class Result:
    answer_text: str
    thinking: str
    thinking_tokens: int
    probes: int
    stopped_by: str              # "agreement", "cap" or "natural"
    probe_log: list = field(default_factory=list)


def think(client: Client, prompt: str, rule: Rule = PRESETS["default"], answer_tokens: int = 512,
          resume: tuple | None = None) -> Result:
    """Generate with budgeted thinking. `prompt` must end inside an open thinking block (see qwen_prompt).

    resume: (thinking so far, its token count, [(probe answer, probability), ...]) to continue a started block.
    """
    ctl = None if rule.k is None else EnoughController(k0=rule.k, alpha=0.0, tau=rule.tau, kmax=rule.k, tmin=rule.tmin)
    thinking, used, probes, log, why = "", 0, 0, [], "natural"
    if resume is not None:
        thinking, used, seen = resume
        for a, pr in seen:
            probes += 1
            if ctl is not None:
                ctl.update(a, pr, used)
    while True:
        step = min(CHUNK, rule.cap - used)
        if step <= 0:
            why = "cap"
            break
        r = client.complete(prompt + thinking, step, stop=["</think>"])
        thinking += r["text"]
        used += r["tokens"]
        if r["finish"] == "stop" or r["tokens"] < step:
            break                                            # the model closed its thinking itself
        if used >= rule.cap:
            why = "cap"
            break
        if ctl is not None:
            p = client.complete(prompt + thinking + PROBE, 40, stop=["\n"], logprobs=True)
            probes += 1
            ans = _answer(p["text"])
            prob = answer_prob(p["token_texts"], p["logprobs"], ans) if ans else 0.0
            log.append({"tokens": used, "answer": ans, "prob": round(prob, 4)})
            if ctl.update(ans, prob, used):
                why = "agreement"
                break
    final = client.complete(prompt + thinking + CLOSE, answer_tokens)
    return Result(final["text"], thinking, used, probes, why, log)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Budgeted thinking for a local reasoning model (OpenAI-compatible server).")
    ap.add_argument("question")
    ap.add_argument("--base-url", default=os.environ.get("ENOUGH_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--preset", default="default", choices=sorted(PRESETS))
    ap.add_argument("--cap", type=int, help="override the preset's token cap")
    a = ap.parse_args(argv)
    rule = PRESETS[a.preset]
    if a.cap:
        rule = Rule(rule.k, rule.tau, rule.tmin, a.cap)
    res = think(Client(a.base_url, a.model), qwen_prompt(a.question), rule)
    print(res.answer_text.strip())
    print(f"\n[thinking tokens: {res.thinking_tokens}, probes: {res.probes}, stopped by: {res.stopped_by}]")


if __name__ == "__main__":
    main()
