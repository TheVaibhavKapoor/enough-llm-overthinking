"""Stopping rules, evaluated on all traces at once.

A rule looks at the answer probes seen so far and decides whether to stop
thinking. The answer returned is the probe answer where it stops; if it never
stops, thinking runs to its natural end (the last probe).

Baselines:
  fixed(B)            cap thinking at B tokens (one forced answer at the cap)
  consistency(k)      stop when the last k probes give the same answer
  cons_conf(k, tau)   ... and the latest probe's answer probability >= tau

Ours ("Enough", churn-adaptive consistency):
  enough(k0, alpha, tau, kmax)
      stop when the last k_req probes agree and confidence >= tau, where
      k_req = min(kmax, k0 + floor(alpha * switches)) and `switches` is how
      many times the probed answer has changed so far. Problems where the
      model keeps changing its mind must show longer agreement before we
      stop; problems it settles quickly stop after k0 probes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .traces import TraceSet


class Features:
    """Per-probe running statistics shared by all rules."""

    def __init__(self, ts: TraceSet):
        self.ts = ts
        N, P = ts.T.shape
        self.valid = np.arange(P)[None, :] < ts.n[:, None]
        cls = ts.CLS
        streak = np.zeros((N, P), dtype=np.int64)
        switches = np.zeros((N, P), dtype=np.int64)
        prev_valid = np.full(N, -1)
        for j in range(P):
            c = cls[:, j]
            if j == 0:
                streak[:, 0] = (c >= 0).astype(int)
            else:
                same = (c >= 0) & (c == cls[:, j - 1])
                streak[:, j] = np.where(same, streak[:, j - 1] + 1, (c >= 0).astype(int))
            changed = (c >= 0) & (prev_valid >= 0) & (c != prev_valid)
            switches[:, j] = (switches[:, j - 1] if j else 0) + changed
            prev_valid = np.where(c >= 0, c, prev_valid)
        self.streak = streak
        self.switches = switches
        self.cumcost = np.cumsum(ts.COST, axis=1)
        # thinking tokens since the answer last differed (or since the start)
        rows = np.arange(N)[:, None]
        before = np.arange(P)[None, :] - streak  # index of the probe just before the current run
        t_before = np.where(before >= 0, ts.T[rows, np.maximum(before, 0)], 0)
        self.since = ts.T - t_before

    def first_index_at(self, tmin: int) -> np.ndarray:
        """Index of the first probe with t >= tmin (last probe if none)."""
        hit = (self.ts.T >= tmin) & self.valid
        return np.where(hit.any(1), hit.argmax(1), self.ts.n - 1)


@dataclass(frozen=True)
class Rule:
    family: str
    params: tuple = field(default_factory=tuple)

    @cached_property
    def name(self) -> str:
        return f"{self.family}(" + ", ".join(f"{k}={v}" for k, v in self.params) + ")"

    @property
    def p(self) -> dict:
        return dict(self.params)

    def stop_mask(self, F: Features) -> np.ndarray:
        ts, p = F.ts, self.p
        if self.family == "full":
            return np.zeros_like(F.valid)
        if self.family == "fixed":
            return ts.T >= p["B"]
        conf_ok = ts.CONF >= p.get("tau", 0.0)
        late = ts.T >= p.get("tmin", 0)
        if self.family in ("consistency", "cons_conf"):
            need = p["k"]
        elif self.family == "cons_conf_cap":
            return ((F.streak >= p["k"]) & conf_ok & late & (ts.CLS >= 0)) | (ts.T >= p["B"])
        elif self.family in ("enough", "enough_wide"):
            need = np.minimum(p["kmax"], p["k0"] + np.floor(p["alpha"] * F.switches).astype(int))
        elif self.family == "enough_cap":
            need = np.minimum(p["kmax"], p["k0"] + np.floor(p["alpha"] * F.switches).astype(int))
            return ((F.streak >= need) & conf_ok & late & (ts.CLS >= 0)) | (ts.T >= p["B"])
        elif self.family == "enough_rel":
            survived = F.since >= p["rho"] * ts.T
            return (F.streak >= p["k0"]) & survived & conf_ok & late & (ts.CLS >= 0)
        else:
            raise ValueError(self.family)
        return (F.streak >= need) & conf_ok & late & (ts.CLS >= 0)

    def first_read(self, F: Features) -> np.ndarray | None:
        """Index of the first probe a deployment must compute (None: only the stopping probe)."""
        p = self.p
        if self.family in ("full", "fixed"):
            return None
        if self.family in ("enough", "enough_rel", "enough_cap", "enough_wide"):
            return np.zeros(len(F.ts), dtype=np.int64)  # counts answer switches from the start
        return np.maximum(0, F.first_index_at(p.get("tmin", 0)) - p["k"] + 1)

    def apply(self, F: Features) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (stop index, correct, thinking tokens, thinking + probe tokens) per trace."""
        ts = F.ts
        m = self.stop_mask(F) & F.valid
        last = ts.n - 1
        j = np.where(m.any(1), m.argmax(1), last)
        rows = np.arange(len(ts))
        ok = ts.OK[rows, j]
        think = ts.T[rows, j]
        first = self.first_read(F)
        at_end = j == last
        if first is None:
            probe = np.where(at_end, 0, ts.COST[rows, j])
        else:
            hi = np.where(at_end, j - 1, j)  # the natural end needs no forced probe
            upto = np.where(hi >= 0, F.cumcost[rows, np.maximum(hi, 0)], 0)
            before = np.where(first > 0, F.cumcost[rows, np.maximum(first - 1, 0)], 0)
            probe = np.where(hi >= first, upto - before, 0)
        return j, ok, think, think + probe


FULL = Rule("full")


def grid() -> dict[str, list[Rule]]:
    """Candidate rules per family, searched by cross-validation."""
    fixed = [Rule("fixed", (("B", b),)) for b in (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144)]
    cons = [Rule("consistency", (("k", k), ("tmin", t)))
            for k in (2, 3, 4, 5, 6, 8, 10, 12) for t in (0, 256, 512, 1024)]
    cc = [Rule("cons_conf", (("k", k), ("tau", tau), ("tmin", t)))
          for k in (2, 3, 4, 5, 6, 8, 10, 12) for tau in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
          for t in (0, 512, 1024)]
    ours = [Rule("enough", (("k0", k0), ("alpha", a), ("tau", tau), ("kmax", km), ("tmin", t)))
            for k0 in (1, 2, 3, 4) for a in (0.25, 0.5, 1.0, 2.0) for tau in (0.0, 0.5, 0.7, 0.9)
            for km in (6, 10, 16) for t in (0, 256, 512)]
    # Ablation: churn-adaptive streak without the confidence gate.
    ours_noconf = [r for r in ours if r.p["tau"] == 0.0]
    # Exploratory variant added after the main result (see paper, Section 6): the current answer
    # must have survived a fraction rho of all thinking so far.
    rel = [Rule("enough_rel", (("k0", k0), ("rho", rho), ("tau", tau), ("tmin", t)))
           for k0 in (2, 3, 4) for rho in (0.3, 0.4, 0.5, 0.6, 0.7) for tau in (0.0, 0.5, 0.7, 0.9)
           for t in (0, 256, 512, 1024)]
    # Exploratory hybrid added during validation (paper, Section 5.6): Enough on easy problems plus a
    # fixed budget cap for hard ones, the "natural next experiment" of the Discussion.
    cap = [Rule("enough_cap", r.params + (("B", b),)) for r in ours for b in (2048, 3072, 4096, 6144)]
    # Fairness checks added during validation (paper, Section 5.6):
    #  - a capped version of the strongest baseline, so the cap's benefit is not credited to Enough;
    #  - Enough over a grid that nests cons_conf (alpha = 0, the same tau and tmin values, k0 up to 12).
    cc_cap = [Rule("cons_conf_cap", r.params + (("B", b),)) for r in cc for b in (2048, 3072, 4096, 6144)]
    wide = [Rule("enough_wide", (("k0", k0), ("alpha", a), ("tau", tau), ("kmax", km), ("tmin", t)))
            for k0 in (1, 2, 3, 4, 6, 8, 10, 12) for a in (0.0, 0.25, 0.5, 1.0, 2.0)
            for tau in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98) for km in (6, 10, 16) for t in (0, 256, 512, 1024)
            if k0 <= km]
    return {"fixed": fixed, "consistency": cons, "cons_conf": cc, "enough": ours,
            "enough_noconf": ours_noconf, "enough_rel": rel, "enough_cap": cap,
            "cons_conf_cap": cc_cap, "enough_wide": wide}
