import math

from enough import budget
from enough.budget import PROBE, Rule, think


class FakeServer:
    """Thinks forever in 128-token chunks; probes return answers from a script."""

    def __init__(self, answers, prob=0.95, natural_after=None):
        self.answers, self.prob, self.natural_after = list(answers), prob, natural_after
        self.calls, self.think_calls = [], 0

    def complete(self, prompt, max_tokens, stop=None, logprobs=False):
        self.calls.append((prompt[-30:], max_tokens))
        if prompt.endswith(PROBE):
            a = self.answers.pop(0) if self.answers else "7"
            toks = list(a) + ["}"]
            lp = [math.log(self.prob)] + [0.0] * (len(toks) - 1)
            return {"text": a + "}", "tokens": len(toks), "finish": "stop", "logprobs": lp, "token_texts": toks}
        if prompt.endswith(budget.CLOSE):
            return {"text": "The answer is 7.", "tokens": 5, "finish": "stop", "logprobs": [], "token_texts": []}
        self.think_calls += 1
        if self.natural_after and self.think_calls >= self.natural_after:
            return {"text": " done", "tokens": 10, "finish": "stop", "logprobs": [], "token_texts": []}
        return {"text": " x" * max_tokens, "tokens": max_tokens, "finish": "length", "logprobs": [], "token_texts": []}


def test_stops_after_k_agreeing_confident_probes_past_tmin():
    s = FakeServer(["3", "5", "7", "7", "7", "7", "7", "7", "7", "7"])
    r = think(s, "q", Rule(k=3, tau=0.9, tmin=512, cap=6144))
    assert r.stopped_by == "agreement" and r.answer_text == "The answer is 7."
    assert r.thinking_tokens == 5 * 128                    # 3rd agreeing "7" comes at probe 5 (640 tokens)
    assert [p["answer"] for p in r.probe_log] == ["3", "5", "7", "7", "7"]


def test_low_confidence_never_stops_on_agreement_so_the_cap_does():
    s = FakeServer(["7"] * 100, prob=0.5)
    r = think(s, "q", Rule(k=2, tau=0.9, tmin=0, cap=1000))
    assert r.stopped_by == "cap" and r.thinking_tokens == 1000


def test_cap_only_preset_does_not_probe():
    s = FakeServer([])
    r = think(s, "q", budget.PRESETS["qwen3-0.6b"])
    assert r.probes == 0 and r.thinking_tokens == 4096 and r.stopped_by == "cap"


def test_natural_end_is_respected():
    s = FakeServer(["1", "2", "3"], natural_after=3)
    r = think(s, "q", Rule(k=3, tau=0.9, tmin=0, cap=6144))
    assert r.stopped_by == "natural" and r.probes == 2


def test_answer_parsing_and_probability():
    assert budget._answer("\\frac{1}{2}} and more") == "\\frac{1}{2}"
    assert budget._answer("no closing brace") is None
    assert abs(budget.answer_prob(["4", "2", "}"], [math.log(0.5), math.log(0.8), 0.0], "42") - 0.4) < 1e-9
