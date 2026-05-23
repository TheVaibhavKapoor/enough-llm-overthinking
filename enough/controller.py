"""Online "Enough" controller for use inside a real generation loop.

Every ~128 thinking tokens, force the model to write its current answer
(e.g. append "</think> The final answer is \\boxed{" and decode greedily),
then call ``controller.update(answer, probability, tokens_so_far)``. When it
returns True, stop thinking and let the model write its final answer.

    ctl = EnoughController()
    while thinking:
        text += generate(128)
        ans, p = probe(text)
        if ctl.update(ans, p, n_tokens):
            break
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .grade import equivalent


@dataclass
class EnoughController:
    k0: int = 2          # agreeing probes needed when the model has never changed its mind
    alpha: float = 1.0   # extra agreeing probes needed per answer switch
    tau: float = 0.5     # minimum probability of the probed answer
    kmax: int = 10       # never require more than this many agreeing probes
    tmin: int = 0        # never stop before this many thinking tokens
    history: list = field(default_factory=list)
    switches: int = 0
    streak: int = 0

    @property
    def required(self) -> int:
        return min(self.kmax, self.k0 + math.floor(self.alpha * self.switches))

    def update(self, answer: str | None, prob: float, tokens: int) -> bool:
        """Record one probe; return True when thinking should stop."""
        prev = next((a for a in reversed(self.history) if a is not None), None)
        if answer is None:
            self.streak = 0
        elif prev is not None and equivalent(answer, prev):
            self.streak = self.streak + 1 if self.history and self.history[-1] is not None else 1
        else:
            if prev is not None:
                self.switches += 1
            self.streak = 1
        self.history.append(answer)
        return (answer is not None and self.streak >= self.required
                and prob >= self.tau and tokens >= self.tmin)
