"""Cross-validated comparison of stopping-rule families.

For each family we pick, on training folds only, the rule with the lowest mean
net cost (thinking + probe tokens) whose accuracy stays within `tol` of full
thinking, then report its accuracy and cost on the held-out fold. Folds are
grouped by problem, so both samples of a problem (and, when models are pooled,
every model's traces of it) sit in the same fold.
"""
from __future__ import annotations

import numpy as np

from .rules import FULL, Features, Rule


class RuleMatrix:
    """Outcomes of every candidate rule on every trace."""

    def __init__(self, F: Features, rules: list[Rule]):
        self.F = F
        self.rules = rules
        out = [r.apply(F) for r in rules]
        self.ok = np.stack([o[1] for o in out]).astype(float)       # (R, N)
        self.think = np.stack([o[2] for o in out]).astype(float)
        self.net = np.stack([o[3] for o in out]).astype(float)
        _, ok, think, net = FULL.apply(F)
        self.base_ok, self.base_think, self.base_net = ok.astype(float), think.astype(float), net.astype(float)


def problem_folds(keys: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    uniq = np.unique(keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {u: perm[i] % k for i, u in enumerate(uniq)}
    return np.array([fold_of[x] for x in keys])


def pick(M: RuleMatrix, mask: np.ndarray, tol: float) -> int:
    """Cheapest rule on `mask` with accuracy >= full-thinking accuracy - tol (-1 = keep full thinking)."""
    base = M.base_ok[mask].mean()
    acc = M.ok[:, mask].mean(1)
    cost = M.net[:, mask].mean(1)
    feasible = acc >= base - tol
    if not feasible.any():
        return -1
    cand = np.where(feasible, cost, np.inf)
    best = int(np.argmin(cand))
    return best if cand[best] < M.base_net[mask].mean() else -1


def cv_select(M: RuleMatrix, folds: np.ndarray, tol: float, train_mask=None):
    """Held-out per-trace outcomes of CV-selected rules.

    Returns dict with per-trace arrays ok/think/net and the list of chosen rule names.
    """
    N = M.ok.shape[1]
    ok, think, net = np.zeros(N), np.zeros(N), np.zeros(N)
    chosen = []
    for f in np.unique(folds):
        test = folds == f
        train = ~test if train_mask is None else (~test & train_mask)
        r = pick(M, train, tol)
        chosen.append("full" if r < 0 else M.rules[r].name)
        src = (M.base_ok, M.base_think, M.base_net) if r < 0 else (M.ok[r], M.think[r], M.net[r])
        ok[test], think[test], net[test] = (s[test] for s in src)
    return {"ok": ok, "think": think, "net": net, "chosen": chosen}


def bootstrap_diff(keys: np.ndarray, a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 0):
    """95% CI of mean(a) - mean(b), resampling problems (paired)."""
    uniq, inv = np.unique(keys, return_inverse=True)
    sa = np.bincount(inv, a, len(uniq))
    sb = np.bincount(inv, b, len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, len(uniq), len(uniq))
        c = cnt[idx].sum()
        diffs[i] = sa[idx].sum() / c - sb[idx].sum() / c
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def summarize(M: RuleMatrix, res: dict, mask=None) -> dict:
    m = np.ones_like(M.base_ok, dtype=bool) if mask is None else mask
    base_acc = M.base_ok[m].mean()
    base_tok = M.base_think[m].mean()
    return {
        "acc": float(res["ok"][m].mean()),
        "acc_change_pts": float(100 * (res["ok"][m].mean() - base_acc)),
        "think_tokens": float(res["think"][m].mean()),
        "net_tokens": float(res["net"][m].mean()),
        "net_saving_pct": float(100 * (1 - res["net"][m].mean() / base_tok)),
    }


def overthinking_stats(F: Features) -> dict:
    """How much thinking happens after the answer has settled for good.

    The settle point is the first probe from which the answer class never
    changes again. Only traces that end correct are counted.
    """
    ts = F.ts
    rows = np.arange(len(ts))
    last = ts.n - 1
    final_cls = ts.CLS[rows, last]
    same = (ts.CLS == final_cls[:, None]) | ~F.valid
    # settled[j] = all probes from j to the end agree with the final answer
    settled = np.flip(np.cumprod(np.flip(same, 1), 1), 1).astype(bool) & F.valid
    settle_j = np.where(settled.any(1), settled.argmax(1), last)
    t_settle = ts.T[rows, settle_j]
    t_end = ts.T[rows, last]
    good = ts.OK[rows, last] & (t_end > 0)
    frac_after = np.where(good, (t_end - t_settle) / np.maximum(t_end, 1), np.nan)
    return {"t_settle": t_settle, "t_end": t_end, "frac_after": frac_after, "good": good}
