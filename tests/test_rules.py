import numpy as np

from enough import rules, traces
from enough.evaluate import RuleMatrix, cv_select, problem_folds
from enough.grade import equivalent, normalize


def trace(answers, gold="5", every=100, natural=None, truncated=False, conf=0.9, pid="p"):
    probes = [{"t": every * (i + 1), "ans": a, "logp": float(np.log(conf)), "n_hes": i}
              for i, a in enumerate(answers)]
    return {"id": pid, "dataset": "toy", "level": 1, "sample": 0, "gold": gold,
            "natural_answer": natural, "truncated": truncated, "probes": probes}


def build(*rs):
    return traces.build([("toy", r) for r in rs])


def test_grading():
    assert equivalent("\\frac{1}{2}", "0.5")
    assert equivalent("1,000", "1000")
    assert not equivalent("3", "4")
    assert normalize("\\text{ 12 }") == "12"


def test_classes_group_equivalent_answers():
    ts = build(trace(["1/2", "0.5", "3", None]))
    assert ts.CLS[0, :4].tolist() == [0, 0, 1, -1]


def test_consistency_stops_after_k_agreeing_probes():
    ts = build(trace(["4", "5", "5", "5", "5", "5"]))
    F = rules.Features(ts)
    j, ok, think, net = rules.Rule("consistency", (("k", 3), ("tmin", 0))).apply(F)
    assert j[0] == 3 and ok[0] and think[0] == 400
    # it read probes 0..3; each costs 11 + len("5") + 1 = 13 tokens
    assert net[0] == 400 + 4 * 13


def test_enough_requires_more_agreement_after_churn():
    calm = trace(["5", "5", "5", "5", "5", "5", "5", "5"], pid="a")
    churn = trace(["1", "2", "3", "5", "5", "5", "5", "5"], pid="b")
    ts = build(calm, churn)
    F = rules.Features(ts)
    r = rules.Rule("enough", (("k0", 2), ("alpha", 1.0), ("tau", 0.0), ("kmax", 10), ("tmin", 0)))
    j = r.apply(F)[0]
    assert j[0] == 1          # calm: two agreeing probes are enough
    assert j[1] == 3 + 5 - 1  # churn: 3 switches -> needs a streak of 5 starting at index 3


def test_full_thinking_uses_natural_answer_and_no_probe_cost():
    ts = build(trace(["4", "4", "4"], natural="5"))
    F = rules.Features(ts)
    j, ok, think, net = rules.FULL.apply(F)
    assert ok[0] and think[0] == 300 and net[0] == 300


def test_fixed_budget_pays_one_probe():
    ts = build(trace(["4", "5", "5", "5"]))
    F = rules.Features(ts)
    j, ok, think, net = rules.Rule("fixed", (("B", 200),)).apply(F)
    assert j[0] == 1 and net[0] == 200 + 13


def test_cv_never_worse_than_tolerance_on_identical_folds():
    rs = [trace(["5"] * 10, pid=f"p{i}") for i in range(10)]
    ts = build(*rs)
    F = rules.Features(ts)
    M = RuleMatrix(F, rules.grid()["consistency"])
    res = cv_select(M, problem_folds(ts.problem_keys(), k=5), tol=0.0)
    assert res["ok"].mean() == 1.0
    assert res["net"].mean() < M.base_net.mean()


def test_online_controller_matches_offline_rule():
    from enough.controller import EnoughController
    rng = np.random.default_rng(0)
    rs = []
    for i in range(200):
        n = int(rng.integers(3, 15))
        ans = [None if rng.random() < 0.1 else str(int(rng.integers(0, 3))) for _ in range(n)]
        rs.append(trace(ans, conf=float(rng.uniform(0.3, 1.0)), pid=f"p{i}"))
    ts = build(*rs)
    F = rules.Features(ts)
    params = dict(k0=2, alpha=0.5, tau=0.6, kmax=6, tmin=300)
    j_off = rules.Rule("enough", tuple(params.items())).apply(F)[0]
    for i, r in enumerate(rs):
        ctl = EnoughController(**params)
        stop = len(r["probes"]) - 1
        for k, p in enumerate(r["probes"]):
            if ctl.update(p["ans"], float(np.exp(p["logp"])), p["t"]):
                stop = k
                break
        assert stop == j_off[i], (i, r["probes"])
