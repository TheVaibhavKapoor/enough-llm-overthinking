import json
import math
from pathlib import Path

import pytest

from enough import budget, dynamic

DATA = Path(__file__).resolve().parent.parent / "data" / "cache" / "qwen3-4b.jsonl"


class Fake:
    """A server whose thinking length and quick-answer confidence depend on the prompt."""

    def __init__(self, n_chunks, quick_conf=0.95):
        self.n_chunks, self.quick_conf, self.k = n_chunks, quick_conf, 0

    def complete(self, prompt, max_tokens, stop=None, logprobs=False):
        if prompt.endswith(budget.PROBE):
            conf = self.quick_conf if prompt.count(" x") <= 128 else 0.97
            toks = ["4", "2", "}"]
            return {"text": "42}", "tokens": 3, "finish": "stop", "logprobs": [math.log(conf), 0.0, 0.0],
                    "token_texts": toks, "prompt_tokens": 50}
        if prompt.endswith(budget.CLOSE):
            return {"text": "So the answer is \\boxed{42}.", "tokens": 8, "finish": "stop", "logprobs": [],
                    "token_texts": [], "prompt_tokens": 50}
        done = prompt.count(" x") + max_tokens >= self.n_chunks * 128
        n = max_tokens
        return {"text": " x" * n, "tokens": n, "finish": "stop" if done else "length", "logprobs": [],
                "token_texts": [], "prompt_tokens": 50}


def test_collect_then_fit_then_run():
    recs = []
    for i in range(30):
        r = dynamic.collect_one(Fake(n_chunks=8 + i % 5), "q", max_think=4096)
        r.update({"id": f"p{i}", "sample": 0, "dataset": "calibration", "level": 0})
        recs.append(r)
    assert all(r["natural_answer"] == "42" and not r["truncated"] for r in recs)
    pol = dynamic.fit(recs, tolerance=0.05)
    assert pol["n_traces"] == 30 and pol["global"] is not None
    res = dynamic.think(Fake(n_chunks=40), "q", pol, max_think=8192)
    assert res.thinking_tokens < 40 * 128                   # stopped well before the natural end
    assert res.probe_log[0]["tier"].startswith("quick_sure")


@pytest.mark.skipif(not DATA.exists(), reason="paper traces not downloaded")
def test_fit_on_real_traces_without_labels():
    recs = [json.loads(ln) for ln in open(DATA)][:600]
    for r in recs:
        r.pop("gold")
    pol = dynamic.fit(recs, tolerance=0.05)
    assert pol["n_traces"] >= 500 and set(pol["tiers"]) <= {f"{q}|{l}" for q in ("quick_sure", "quick_unsure", "no_answer")
                                                          for l in ("short", "long")}
    rules = [v["rule"] for v in pol["tiers"].values() if v["rule"]]
    assert rules and all(r["cap"] >= dynamic.T_DECIDE for r in rules)
    tier, rule = dynamic.rule_for(pol, 10, 0.95)
    assert tier == "quick_sure|short"
