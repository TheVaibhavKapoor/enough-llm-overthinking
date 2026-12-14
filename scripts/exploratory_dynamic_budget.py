"""Exploratory (added after the paper): does a *dynamic* budget beat one global rule?

Policies, all chosen by the paper's grouped 5-fold cross-validation at a 2-point tolerance and scored held out:
  global       one rule (fixed cap, cons+conf, or cons+conf+cap) for every problem
  oracle_tier  one rule per difficulty bucket (GSM8K, MATH L1-2, L3-4, L5, AIME): an upper bound, since the
               bucket is a label a deployment does not have
  early_tier   one rule per *label-free* tier decided after 512 thinking tokens, from what the probes show:
                 done     the model finished thinking before 512 tokens
                 settled  probes up to 512 tokens show one answer, last confidence >= 0.9
                 unsure   anything else
  quick_tier   one rule per label-free tier decided at the FIRST probe (~100 thinking tokens): the model's
               quick answer is confident (>= 0.9), present but unsure, or missing
  length_tier  one rule per prompt-length half (short / long, split at the median prompt length)
  quick_x_len  the two signals crossed (6 tiers)
Rules that could stop before the tier is known are excluded from the tiered policies (tmin >= 512, cap >= 512),
and the global policy is reported both with and without that restriction.

Writes results/exploratory_dynamic_budget.json and prints a table.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from enough import data, rules, traces  # noqa: E402
from enough import evaluate as ev  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_experiments import bucket  # noqa: E402

TOL, T_DECIDE = 0.02, 512
TOL_LF = float(os.environ.get("ENOUGH_TOL_LF", 0.02))   # label-free: allowed drop in agreement with the full answer


def early_tier(ts: traces.TraceSet) -> np.ndarray:
    rows = np.arange(len(ts))
    out = np.empty(len(ts), dtype=object)
    end = ts.T[rows, ts.n - 1]
    for i in rows:
        if end[i] <= T_DECIDE:
            out[i] = "done"
            continue
        upto = (ts.T[i, : ts.n[i]] <= T_DECIDE)
        cls = ts.CLS[i, : ts.n[i]][upto]
        conf = ts.CONF[i, : ts.n[i]][upto]
        seen = set(int(c) for c in cls if c >= 0)
        out[i] = "settled" if (len(seen) == 1 and len(cls) and cls[-1] >= 0 and conf[-1] >= 0.9) else "unsure"
    return out


def quick_tier(ts: traces.TraceSet) -> np.ndarray:
    c, a = ts.CONF[:, 0], ts.CLS[:, 0] >= 0
    return np.where(~a, "no_answer", np.where(c >= 0.9, "quick_sure", "quick_unsure")).astype(object)


def prompt_lengths(model: str, ts: traces.TraceSet) -> np.ndarray:
    lens = {}
    with open(data.fetch(model)) as f:
        for line in f:
            r = json.loads(line)
            lens[(r["id"], r["sample"])] = r["prompt_len"]
    return np.array([lens[(m["id"], m["sample"])] for m in ts.meta])


def tiered_select(M: ev.RuleMatrix, folds: np.ndarray, tiers: np.ndarray, allowed: np.ndarray, tol: float = TOL):
    """CV: for each fold, pick the cheapest allowed rule per tier on the training part (tier-wise tolerance)."""
    N = M.ok.shape[1]
    ok, net = np.zeros(N), np.zeros(N)
    chosen = {}
    sub = ev.RuleMatrix.__new__(ev.RuleMatrix)
    for f in np.unique(folds):
        test = folds == f
        for t in np.unique(tiers):
            tr, te = (~test) & (tiers == t), test & (tiers == t)
            if not te.any():
                continue
            sub.ok, sub.net, sub.rules = M.ok[allowed], M.net[allowed], [r for r, a in zip(M.rules, allowed) if a]
            sub.base_ok, sub.base_net = M.base_ok, M.base_net
            r = ev.pick(sub, tr, tol) if tr.any() else -1
            chosen.setdefault(t, []).append("full" if r < 0 else sub.rules[r].name)
            ok[te] = M.base_ok[te] if r < 0 else sub.ok[r][te]
            net[te] = M.base_net[te] if r < 0 else sub.net[r][te]
    return {"ok": ok, "net": net, "chosen": chosen}


def main():
    paths = {m: data.fetch(m) for m in data.MODELS}
    ts_all = traces.load(paths)
    g = rules.grid()
    cands = g["fixed"] + g["cons_conf"] + g["cons_conf_cap"]
    late_ok = np.array([r.p.get("tmin", T_DECIDE) >= T_DECIDE and r.p.get("B", 10**9) >= T_DECIDE for r in cands])
    models = ts_all.field("model")
    out = {"tolerance_pts": 100 * TOL, "decide_at_tokens": T_DECIDE, "models": {}}
    rows_txt = []
    for m in data.MODELS:
        mask = models == m
        ts = ts_all.subset(mask)
        F = rules.Features(ts)
        M = ev.RuleMatrix(F, cands)
        keys = ts.problem_keys()
        folds = ev.problem_folds(keys, k=5, seed=0)
        base_tok = M.base_think.mean()
        res = {}
        g_all = ev.cv_select(M, folds, TOL)
        res["global"] = {"ok": g_all["ok"], "net": g_all["net"], "chosen": g_all["chosen"]}
        sub = ev.RuleMatrix.__new__(ev.RuleMatrix)
        sub.ok, sub.think, sub.net = M.ok[late_ok], M.think[late_ok], M.net[late_ok]
        sub.rules = [r for r, a in zip(cands, late_ok) if a]
        sub.base_ok, sub.base_think, sub.base_net = M.base_ok, M.base_think, M.base_net
        g_late = ev.cv_select(sub, folds, TOL)
        res["global_late"] = {"ok": g_late["ok"], "net": g_late["net"], "chosen": g_late["chosen"]}
        oracle = np.array([bucket(x) for x in ts.meta], dtype=object)
        early = early_tier(ts)
        res["oracle_tier"] = tiered_select(M, folds, oracle, late_ok)
        res["early_tier"] = tiered_select(M, folds, early, late_ok)
        quick = quick_tier(ts)
        plen = prompt_lengths(m, ts)
        length = np.where(plen <= np.median(plen), "short", "long").astype(object)
        res["quick_tier"] = tiered_select(M, folds, quick, late_ok)
        res["length_tier"] = tiered_select(M, folds, length, late_ok)
        res["quick_x_len"] = tiered_select(M, folds, np.array([f"{a}|{b}" for a, b in zip(quick, length)], dtype=object), late_ok)
        # Label-free calibration: select rules by agreement with the model's own full-thinking answer
        # (no gold labels), then score held out against gold.
        rows = np.arange(len(ts))
        final_cls = ts.CLS[rows, ts.n - 1]
        L = ev.RuleMatrix.__new__(ev.RuleMatrix)
        stops = np.stack([r.apply(F)[0] for r in cands])                      # (R, N) stop index
        L.ok = (ts.CLS[rows[None, :], stops] == final_cls[None, :]).astype(float)
        L.net, L.think, L.rules = M.net, M.think, cands
        L.base_ok, L.base_net, L.base_think = np.ones(len(ts)), M.base_net, M.base_think
        lf_tiers = np.array([f"{a}|{b}" for a, b in zip(quick, length)], dtype=object)
        lf = tiered_select(L, folds, lf_tiers, late_ok, TOL_LF)
        # map the label-free choices back to gold outcomes
        gold = {"ok": np.zeros(len(ts)), "net": lf["net"], "chosen": lf["chosen"]}
        for f in np.unique(folds):
            test = folds == f
            for t in np.unique(lf_tiers):
                te = test & (lf_tiers == t)
                if not te.any():
                    continue
                tr = (~test) & (lf_tiers == t)
                sub = ev.RuleMatrix.__new__(ev.RuleMatrix)
                sub.ok, sub.net = L.ok[late_ok], L.net[late_ok]
                sub.base_ok, sub.base_net = L.base_ok, L.base_net
                r = ev.pick(sub, tr, TOL_LF) if tr.any() else -1
                gold["ok"][te] = M.base_ok[te] if r < 0 else M.ok[late_ok][r][te]
        res["label_free_quick_x_len"] = gold
        lg = ev.cv_select(L, folds, TOL_LF)
        res["label_free_global"] = {"ok": np.where(np.array([True] * len(ts)), 0, 0).astype(float), "net": lg["net"], "chosen": lg["chosen"]}
        for f in np.unique(folds):
            test = folds == f
            r = ev.pick(L, ~test, TOL_LF)
            res["label_free_global"]["ok"][test] = M.base_ok[test] if r < 0 else M.ok[r][test]
        summ = {}
        for name, r in res.items():
            summ[name] = {"acc_change_pts": float(100 * (r["ok"].mean() - M.base_ok.mean())),
                          "net_saving_pct": float(100 * (1 - r["net"].mean() / base_tok)),
                          "chosen": r["chosen"]}
        for name in ("oracle_tier", "early_tier", "quick_tier", "length_tier", "quick_x_len", "label_free_quick_x_len", "label_free_global"):
            lo, hi = ev.bootstrap_diff(keys, res[name]["net"], res["global"]["net"])
            alo, ahi = ev.bootstrap_diff(keys, res[name]["ok"], res["global"]["ok"])
            summ[name]["vs_global"] = {"net_tokens_diff": float(res[name]["net"].mean() - res["global"]["net"].mean()),
                                       "ci": [lo, hi],
                                       "acc_diff_pts": float(100 * (res[name]["ok"].mean() - res["global"]["ok"].mean())),
                                       "acc_ci_pts": [100 * alo, 100 * ahi]}
        qt, qc = np.unique(quick, return_counts=True)
        summ["quick_tier_shares"] = {str(t): float(c / len(quick)) for t, c in zip(qt, qc)}
        summ["quick_tier_mean_thinking"] = {str(t): float(M.base_think[quick == t].mean()) for t in qt}
        summ["quick_tier_full_accuracy"] = {str(t): float(M.base_ok[quick == t].mean()) for t in qt}
        tiers, counts = np.unique(early, return_counts=True)
        summ["early_tier_shares"] = {str(t): float(c / len(early)) for t, c in zip(tiers, counts)}
        summ["early_tier_mean_thinking"] = {str(t): float(M.base_think[early == t].mean()) for t in tiers}
        summ["early_tier_full_accuracy"] = {str(t): float(M.base_ok[early == t].mean()) for t in tiers}
        out["models"][m] = summ
        rows_txt.append(f"{m:16s} " + "  ".join(f"{n}: {summ[n]['net_saving_pct']:5.1f}% / {summ[n]['acc_change_pts']:+.2f}"
                                                for n in ("global", "quick_x_len", "label_free_global", "label_free_quick_x_len")))
    out["label_free_tolerance"] = TOL_LF
    suffix = "" if TOL_LF == 0.02 else f"_lf{int(round(100 * TOL_LF))}"
    with open(os.path.join(ROOT, "results", f"exploratory_dynamic_budget{suffix}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(rows_txt))
    for m, s in out["models"].items():
        for n in ("quick_x_len", "label_free_global", "label_free_quick_x_len"):
            v = s[n]["vs_global"]
            print(f"{m:16s} {n:12s} vs global: {v['net_tokens_diff']:+7.1f} tokens [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}], acc {v['acc_diff_pts']:+.2f}")
        print(m, "quick tiers:", {k: round(v, 3) for k, v in s["quick_tier_shares"].items()}, s["quick_tier_mean_thinking"])


if __name__ == "__main__":
    main()
