"""Dynamic thinking budgets: look at the task first, then decide how much thinking it gets.

One fixed rule for every request wastes tokens on easy ones and starves hard ones. This module learns a
*budget policy* for your own model and your own kind of requests, without labels:

  1. collect   run ~50-200 of your typical prompts with full thinking, probing the answer every 128 tokens
               (enough.dynamic.collect, or `enough-dynamic collect`). Output: JSONL traces.
  2. fit       for each *tier* of request, pick the cheapest stopping rule (token cap, agreement + confidence,
               or both) whose answers still agree with full thinking on >= (1 - tolerance) of that tier's
               traces. No gold answers are needed: agreement with the model's own full answer is the target.
               Output: policy.json.
  3. run       for a new request, think for one chunk, read the model's quick answer, place the request in a
               tier, and apply that tier's rule for the rest of the thinking.

Tiers combine two signals available before most thinking is spent:
  * prompt length: short or long, split at the median of the calibration prompts
  * the quick answer at the first probe: confident (>= 0.9), present but unsure, or missing

What was measured (paper repo, results/exploratory_dynamic_budget*.json, held out by 5-fold CV): with gold labels,
these tiers beat the best single rule on Qwen3-1.7B (-227 tokens per problem [-295, -163], same accuracy), tie on
Qwen3-4B and R1-Distill, and lose on Qwen3-0.6B (+98 [+43, +155]). Fitting on agreement instead of gold is more
conservative: at the same 2% tolerance it saves less but costs under 1 accuracy point. Because tiers can lose, `fit`
also scores the single best rule on the same traces and keeps tiers only when they win on held-out folds.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict

import numpy as np

from . import budget, rules, traces
from . import evaluate as ev
from .budget import CHUNK, CLOSE, PROBE, Client, Rule, _answer, answer_prob

T_DECIDE = 512             # tiered rules never stop before this many thinking tokens
MIN_TIER = 15              # a tier with fewer calibration traces falls back to the global rule


# ---------------------------------------------------------------- 1. collect

def collect_one(client: Client, prompt: str, max_think: int = 8192) -> dict:
    """Full thinking with a probe every CHUNK tokens, in the trace format of the paper's data."""
    thinking, used, probes, prompt_len, truncated = "", 0, [], None, True
    while used < max_think:
        r = client.complete(prompt + thinking, min(CHUNK, max_think - used), stop=["</think>"])
        if prompt_len is None:
            prompt_len = r.get("prompt_tokens")
        thinking += r["text"]
        used += r["tokens"]
        finished = r["finish"] == "stop" or r["tokens"] < CHUNK
        p = client.complete(prompt + thinking + PROBE, 40, stop=["\n"], logprobs=True)
        ans = _answer(p["text"])
        probes.append({"t": used, "ans": ans, "logp": math.log(max(answer_prob(p["token_texts"], p["logprobs"], ans), 1e-12))
                       if ans else None})
        if finished:
            truncated = False
            break
    natural = None
    if not truncated:
        final = client.complete(prompt + thinking + CLOSE, 512)
        natural = _answer(final["text"].split("\\boxed{", 1)[1]) if "\\boxed{" in final["text"] else None
    return {"prompt_len": prompt_len or len(prompt) // 4, "think_len": used, "truncated": truncated,
            "natural_answer": natural, "probes": probes}


def collect(client: Client, prompts: list[str], out_path: str, max_think: int = 8192, log=print):
    with open(out_path, "a") as f:
        for i, q in enumerate(prompts):
            r = collect_one(client, budget.qwen_prompt(q), max_think)
            r.update({"id": f"p{i}", "sample": 0, "dataset": "calibration", "level": 0})
            f.write(json.dumps(r) + "\n")
            f.flush()
            log(f"[{i + 1}/{len(prompts)}] {r['think_len']} thinking tokens, answer {r['natural_answer']}")


# ---------------------------------------------------------------- 2. fit

def _tier(prompt_len: int, quick_conf: float | None, median_len: float) -> str:
    q = "no_answer" if quick_conf is None else ("quick_sure" if quick_conf >= 0.9 else "quick_unsure")
    return f"{q}|{'short' if prompt_len <= median_len else 'long'}"


def _rule_of(r: rules.Rule) -> dict:
    p = r.p
    if r.family == "fixed":
        return asdict(Rule(k=None, cap=p["B"]))
    return asdict(Rule(k=p["k"], tau=p["tau"], tmin=p["tmin"], cap=p.get("B", 1 << 30)))


def fit(records: list[dict], tolerance: float = 0.05, folds: int = 5) -> dict:
    """Learn a tiered budget policy from label-free calibration traces (see module docstring)."""
    recs = []
    for r in records:
        r = dict(r)
        r["gold"] = r.get("natural_answer") or next((p["ans"] for p in reversed(r["probes"]) if p["ans"]), None)
        if r["gold"] is not None and r["probes"]:
            recs.append(("calibration", r))
    if len(recs) < 20:
        raise ValueError(f"need at least 20 usable calibration traces, got {len(recs)}")
    ts = traces.build(recs)
    F = rules.Features(ts)
    g = rules.grid()
    cands = [r for r in g["fixed"] + g["cons_conf"] + g["cons_conf_cap"]
             if r.p.get("tmin", T_DECIDE) >= T_DECIDE and r.p.get("B", 1 << 30) >= T_DECIDE]
    M = ev.RuleMatrix(F, cands)
    plen = np.array([r["prompt_len"] for _, r in recs])
    median = float(np.median(plen))
    quick = [ts.CONF[i, 0] if ts.CLS[i, 0] >= 0 else None for i in range(len(ts))]
    tiers = np.array([_tier(pl, qc, median) for pl, qc in zip(plen, quick)], dtype=object)
    keys = np.array([f"{i}" for i in range(len(ts))])
    fold = ev.problem_folds(keys, k=folds, seed=0)

    def choose(mask):
        r = ev.pick(M, mask, tolerance)
        return None if r < 0 else r

    def held_out(tiered: bool):
        net = np.zeros(len(ts))
        for f in np.unique(fold):
            test, train = fold == f, fold != f
            glob = choose(train)
            for t in np.unique(tiers) if tiered else [None]:
                te = test & (tiers == t) if tiered else test
                tr = train & (tiers == t) if tiered else train
                r = choose(tr) if (tiered and tr.sum() >= MIN_TIER) else glob
                net[te] = (M.base_net if r is None else M.net[r])[te]
        return net.mean()

    use_tiers = held_out(True) < held_out(False)
    glob = choose(np.ones(len(ts), bool))
    policy = {"tolerance": tolerance, "n_traces": len(ts), "prompt_len_median": median, "use_tiers": bool(use_tiers),
              "global": None if glob is None else _rule_of(cands[glob]),
              "mean_full_thinking": float(M.base_think.mean()), "tiers": {}}
    for t in np.unique(tiers):
        m = tiers == t
        r = choose(m) if m.sum() >= MIN_TIER else glob
        policy["tiers"][str(t)] = {"n": int(m.sum()), "rule": None if r is None else _rule_of(cands[r]),
                                   "mean_full_thinking": float(M.base_think[m].mean())}
    return policy


# ---------------------------------------------------------------- 3. run

def rule_for(policy: dict, prompt_len: int, quick_conf: float | None) -> tuple[str, Rule | None]:
    tier = _tier(prompt_len, quick_conf, policy["prompt_len_median"])
    spec = policy["tiers"].get(tier, {}).get("rule") if policy["use_tiers"] else None
    spec = spec if (policy["use_tiers"] and tier in policy["tiers"]) else policy["global"]
    return tier, None if spec is None else Rule(**spec)


def think(client: Client, prompt: str, policy: dict, max_think: int = 16384, answer_tokens: int = 512) -> budget.Result:
    """Think one chunk, read the quick answer, pick the tier's rule, and continue under it."""
    first = client.complete(prompt, CHUNK, stop=["</think>"])
    thinking, used = first["text"], first["tokens"]
    prompt_len = first.get("prompt_tokens") or len(prompt) // 4
    if first["finish"] == "stop" or used < CHUNK:
        final = client.complete(prompt + thinking + CLOSE, answer_tokens)
        return budget.Result(final["text"], thinking, used, 0, "natural", [{"tier": "done"}])
    p = client.complete(prompt + thinking + PROBE, 40, stop=["\n"], logprobs=True)
    ans = _answer(p["text"])
    conf = answer_prob(p["token_texts"], p["logprobs"], ans) if ans else None
    tier, rule = rule_for(policy, prompt_len, conf)
    rule = rule or Rule(k=None, cap=max_think)                        # "full": think up to the safety limit
    res = budget.think(client, prompt, rule, answer_tokens, resume=(thinking, used, [(ans, conf or 0.0)]))
    res.probe_log.insert(0, {"tier": tier, "rule": asdict(rule), "quick_answer": ans, "quick_conf": conf})
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="enough-dynamic", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "run"):
        s = sub.add_parser(name)
        s.add_argument("--base-url", default="http://localhost:8000/v1")
        s.add_argument("--model", required=True)
    c = sub.choices["collect"]
    c.add_argument("prompts", help="text file, one prompt per line")
    c.add_argument("--out", default="calibration.jsonl")
    c.add_argument("--max-think", type=int, default=8192)
    f = sub.add_parser("fit")
    f.add_argument("traces")
    f.add_argument("--out", default="policy.json")
    f.add_argument("--tolerance", type=float, default=0.05,
                   help="allowed share of answers that differ from full thinking (default 0.05)")
    r = sub.choices["run"]
    r.add_argument("question")
    r.add_argument("--policy", default="policy.json")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        prompts = [ln.strip() for ln in open(a.prompts) if ln.strip()]
        collect(Client(a.base_url, a.model), prompts, a.out, a.max_think)
    elif a.cmd == "fit":
        recs = [json.loads(ln) for ln in open(a.traces) if ln.strip()]
        pol = fit(recs, a.tolerance)
        json.dump(pol, open(a.out, "w"), indent=1)
        print(json.dumps({k: pol[k] for k in ("n_traces", "use_tiers", "global")}, indent=1))
        for t, v in pol["tiers"].items():
            print(f"  {t:24s} n={v['n']:4d}  rule={v['rule']}")
    else:
        res = think(Client(a.base_url, a.model), budget.qwen_prompt(a.question), json.load(open(a.policy)))
        print(res.answer_text.strip())
        print(f"\n[{res.probe_log[0]} | thinking tokens {res.thinking_tokens}, stopped by {res.stopped_by}]", file=sys.stderr)


if __name__ == "__main__":
    main()
