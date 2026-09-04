"""Run every experiment in the paper and write results/results.json.

Usage:  python scripts/run_experiments.py   (CPU only, a few minutes)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from enough import data, rules, traces  # noqa: E402
from enough import evaluate as ev  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TOLS = {"0.5pt": 0.005, "2pt": 0.02}
BASELINES = ("fixed", "consistency", "cons_conf")


def bucket(meta: dict) -> str:
    if meta["dataset"] == "gsm8k":
        return "GSM8K"
    if meta["dataset"] == "aime":
        return "AIME"
    lv = meta["level"]
    return "MATH L1-2" if lv <= 2 else ("MATH L3-4" if lv <= 4 else "MATH L5")


BUCKETS = ("GSM8K", "MATH L1-2", "MATH L3-4", "MATH L5", "AIME")


def families(g):
    fam = {k: g[k] for k in BASELINES}
    fam["best_baseline"] = sum((g[k] for k in BASELINES), [])
    fam["enough"] = g["enough"]
    fam["enough_noconf"] = g["enough_noconf"]
    fam["enough_rel"] = g["enough_rel"]
    fam["enough_cap"] = g["enough_cap"]
    fam["best_baseline_capped"] = fam["best_baseline"] + g["cons_conf_cap"]
    fam["enough_wide"] = g["enough_wide"]
    return fam


def matrices(F, fam):
    return {name: ev.RuleMatrix(F, rs) for name, rs in fam.items()}


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    paths = {m: data.fetch(m) for m in data.MODELS}
    ts_all = traces.load(paths)
    print(f"loaded {len(ts_all)} traces in {time.time() - t0:.0f}s", flush=True)
    g = rules.grid()
    fam = families(g)
    models = ts_all.field("model")
    buckets = np.array([bucket(m) for m in ts_all.meta])
    out = {"n_traces": len(ts_all), "models": {}, "transfer": {},
           "grid_sizes": {k: len(v) for k, v in fam.items()}}

    # ---- per model: overthinking stats and cross-validated rule selection
    for m in data.MODELS:
        mask = models == m
        ts = ts_all.subset(mask)
        F = rules.Features(ts)
        b = buckets[mask]
        keys = ts.problem_keys()
        folds = ev.problem_folds(keys, k=5, seed=0)
        rows = np.arange(len(ts))
        full_ok = ts.OK[rows, ts.n - 1]
        st = ev.overthinking_stats(F)
        over = {}
        for bk in BUCKETS + ("all",):
            sel = (b == bk) if bk != "all" else np.ones(len(ts), bool)
            good = sel & st["good"]
            over[bk] = {
                "n": int(sel.sum()),
                "accuracy": float(full_ok[sel].mean()),
                "mean_thinking_tokens": float(ts.T[rows, ts.n - 1][sel].mean()),
                "truncated_pct": float(100 * np.mean([ts.meta[i]["truncated"] for i in np.flatnonzero(sel)])),
                "pct_thinking_after_settle": float(100 * np.nanmean(st["frac_after"][good])) if good.any() else None,
                "pct_settled_in_first_quarter": float(100 * np.mean(st["frac_after"][good] >= 0.75)) if good.any() else None,
                # token-weighted share: thinking after settling / all thinking, over correct traces
                "pct_thinking_after_settle_token_weighted": float(100 * (st["t_end"] - st["t_settle"])[good].sum()
                                                                  / max(1, st["t_end"][good].sum())) if good.any() else None,
            }
        # Gap analysis: an oracle that stops exactly where the answer settles for good, and how often
        # k agreeing probes point to an answer the model later abandons ("premature agreement").
        t_end_all = ts.T[rows, ts.n - 1]
        gap = {"oracle_settle_saving_pct": float(100 * (1 - st["t_settle"].mean() / t_end_all.mean()))}
        for k in (2, 3, 4):
            final_cls = ts.CLS[rows, ts.n - 1]
            agree = (F.streak >= k) & F.valid & (ts.CLS >= 0)
            agree_wrong_final = agree & (ts.CLS != final_cls[:, None])
            gap[f"premature_agreement_k{k}_pct"] = float(100 * agree_wrong_final.any(1).mean())
            agree_wrong_gold = agree & ~ts.OK & ts.OK[rows, ts.n - 1][:, None]
            gap[f"agree_on_wrong_then_recover_k{k}_pct"] = float(100 * agree_wrong_gold.any(1).mean())  # of all traces
            gap[f"agree_on_wrong_then_recover_k{k}_pct_of_correct"] = float(100 * agree_wrong_gold.any(1)[full_ok].mean())
        Ms = matrices(F, fam)
        sel_out = {}
        for tname, tol in TOLS.items():
            res = {name: ev.cv_select(M, folds, tol) for name, M in Ms.items()}
            M0 = Ms["enough"]
            fam_sum = {}
            for name, r in res.items():
                s = ev.summarize(M0, r)
                s["chosen"] = r["chosen"]
                s["by_bucket"] = {bk: ev.summarize(M0, r, b == bk) for bk in BUCKETS}
                fam_sum[name] = s
            # paired bootstrap: net tokens of ours minus best baseline (negative = ours cheaper)
            lo, hi = ev.bootstrap_diff(keys, res["enough"]["net"], res["best_baseline"]["net"])
            alo, ahi = ev.bootstrap_diff(keys, res["enough"]["ok"], res["best_baseline"]["ok"])
            fam_sum["paired_vs_best_baseline"] = {
                "net_tokens_diff": float(res["enough"]["net"].mean() - res["best_baseline"]["net"].mean()),
                "net_tokens_diff_ci95": [lo, hi],
                "acc_diff_pts": float(100 * (res["enough"]["ok"].mean() - res["best_baseline"]["ok"].mean())),
                "acc_diff_ci95_pts": [100 * alo, 100 * ahi],
            }
            # exploratory: Enough with a budget cap vs the best baseline
            lo, hi = ev.bootstrap_diff(keys, res["enough_cap"]["net"], res["best_baseline"]["net"])
            alo, ahi = ev.bootstrap_diff(keys, res["enough_cap"]["ok"], res["best_baseline"]["ok"])
            fam_sum["paired_cap_vs_best_baseline"] = {
                "net_tokens_diff": float(res["enough_cap"]["net"].mean() - res["best_baseline"]["net"].mean()),
                "net_tokens_diff_ci95": [lo, hi],
                "acc_diff_pts": float(100 * (res["enough_cap"]["ok"].mean() - res["best_baseline"]["ok"].mean())),
                "acc_diff_ci95_pts": [100 * alo, 100 * ahi],
            }
            # validation-pass fairness checks: the cap against a capped baseline, and Enough on a grid
            # that nests cons_conf
            for lab, a_, b_ in (("paired_cap_vs_capped_baseline", "enough_cap", "best_baseline_capped"),
                                ("paired_wide_vs_best_baseline", "enough_wide", "best_baseline")):
                lo, hi = ev.bootstrap_diff(keys, res[a_]["net"], res[b_]["net"])
                alo, ahi = ev.bootstrap_diff(keys, res[a_]["ok"], res[b_]["ok"])
                fam_sum[lab] = {
                    "net_tokens_diff": float(res[a_]["net"].mean() - res[b_]["net"].mean()),
                    "net_tokens_diff_ci95": [lo, hi],
                    "acc_diff_pts": float(100 * (res[a_]["ok"].mean() - res[b_]["ok"].mean())),
                    "acc_diff_ci95_pts": [100 * alo, 100 * ahi],
                }
            # same comparison restricted to easy problems (GSM8K, MATH levels 1-2) and to hard ones
            for sub, subm in (("easy", np.isin(b, ("GSM8K", "MATH L1-2"))),
                              ("hard", np.isin(b, ("MATH L5", "AIME")))):
                ks = keys[subm]
                e, bb = res["enough"], res["best_baseline"]
                lo, hi = ev.bootstrap_diff(ks, e["net"][subm], bb["net"][subm])
                alo, ahi = ev.bootstrap_diff(ks, e["ok"][subm], bb["ok"][subm])
                fam_sum[f"paired_vs_best_baseline_{sub}"] = {
                    "net_tokens_diff": float(e["net"][subm].mean() - bb["net"][subm].mean()),
                    "net_tokens_diff_ci95": [lo, hi],
                    "acc_diff_pts": float(100 * (e["ok"][subm].mean() - bb["ok"][subm].mean())),
                    "acc_diff_ci95_pts": [100 * alo, 100 * ahi],
                }
            sel_out[tname] = fam_sum
        # accuracy / cost frontier of every candidate rule, for the figure
        frontier = {name: {"acc": (100 * Ms[name].ok.mean(1)).round(3).tolist(),
                           "net": Ms[name].net.mean(1).round(1).tolist()}
                    for name in ("fixed", "consistency", "cons_conf", "enough")}
        out["models"][m] = {
            "label": data.MODEL_LABELS[m],
            "full": {"acc": float(full_ok.mean()), "think_tokens": float(ts.T[rows, ts.n - 1].mean())},
            "overthinking": over,
            "gap": gap,
            "selection": sel_out,
            "frontier": frontier,
        }
        print(f"{m}: done ({time.time() - t0:.0f}s)", flush=True)

    # ---- leave-one-model-out transfer: choose the rule on three models, test on the fourth
    F_all = rules.Features(ts_all)
    Ms_all = matrices(F_all, {k: fam[k] for k in ("best_baseline", "enough")})
    for tname, tol in TOLS.items():
        out["transfer"][tname] = {}
        for m in data.MODELS:
            test = models == m
            row = {}
            for name, M in Ms_all.items():
                r = ev.pick(M, ~test, tol)
                okv = M.base_ok if r < 0 else M.ok[r]
                netv = M.base_net if r < 0 else M.net[r]
                row[name] = {
                    "rule": "full" if r < 0 else M.rules[r].name,
                    "acc_change_pts": float(100 * (okv[test].mean() - M.base_ok[test].mean())),
                    "net_saving_pct": float(100 * (1 - netv[test].mean() / M.base_think[test].mean())),
                }
            out["transfer"][tname][m] = row

    out["runtime_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote results/results.json in {out['runtime_s']}s")


if __name__ == "__main__":
    main()
