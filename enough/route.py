"""Route a request to a reasoning tier *before* a hosted agent starts thinking (Codex, Claude Code).

Hosted models do not expose per-probe control, so the dynamic part happens up front: score the request,
pick a tier, and launch the agent with that tier's reasoning setting.

    tier       Codex profile (model_reasoning_effort)   Claude Code (MAX_THINKING_TOKENS)
    light      light    -> "low"                        4,000
    standard   standard -> "medium"                     16,000
    deep       deep     -> "high"                       32,000

    enough-route "rename the variable foo to bar in utils.py"        # prints the tier and why
    enough-route --run codex "why does the cache test fail on CI?"    # launches: codex --profile <tier> "..."
    enough-route --run claude "design a migration plan for ..."       # launches with MAX_THINKING_TOKENS set

The score is a transparent heuristic, not a trained model, and it was NOT evaluated in the paper. It encodes
the paper's main observation (most wasted thinking is on easy requests, hard ones need room) as rules you can
read and change: signals of a small, local edit push towards `light`; signals of open-ended reasoning, debugging
or many interacting parts push towards `deep`. Override any time with --tier. Tier settings live in TIERS.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

TIERS = {
    "light": {"codex_profile": "light", "effort": "low", "max_thinking_tokens": 4000},
    "standard": {"codex_profile": "standard", "effort": "medium", "max_thinking_tokens": 16000},
    "deep": {"codex_profile": "deep", "effort": "high", "max_thinking_tokens": 32000},
}

LIGHT = [r"\b(rename|typo|spelling|format|reformat|lint|bump|update the version|add a comment|docstring|"
         r"move (the )?file|delete (the )?(line|file)|fix the import|sort imports|what is|what's|list|show me)\b"]
DEEP = [r"\b(why|debug|root cause|race|deadlock|leak|flaky|intermittent|prove|derive|design|architect|"
        r"trade-?offs?|migrat\w*|refactor (the|our) (whole|entire)|optimi[sz]e|performance|security|concurren\w*|"
        r"algorithm|complexity|plan)\b"]
TRACE = re.compile(r"(Traceback \(most recent call last\)|^\s+at .+\(.+:\d+\)|Exception|Error:)", re.M)
FILES = re.compile(r"\b[\w./-]+\.(py|ts|tsx|js|go|rs|java|kt|c|cc|cpp|h|rb|cs|swift|sql|yaml|yml|toml|json)\b")


@dataclass
class Decision:
    tier: str
    score: float
    reasons: list


def score(text: str) -> Decision:
    t = text.lower()
    s, why = 0.0, []
    words = len(text.split())
    light = sum(len(re.findall(p, t)) for p in LIGHT)
    deep = sum(len(re.findall(p, t)) for p in DEEP)
    if words <= 12 and not deep:
        s -= 1.0
        why.append(f"short request ({words} words)")
    elif words >= 120:
        s += 1.0
        why.append(f"long request ({words} words)")
    if light:
        s -= 1.0 * min(light, 2)
        why.append(f"{light} small-edit / lookup cue(s)")
    if deep:
        s += 1.0 * min(deep, 3)
        why.append(f"{deep} reasoning / debugging cue(s)")
    if TRACE.search(text):
        s += 1.0
        why.append("stack trace or error output")
    files = len(set(m.group(0) for m in FILES.finditer(text)))
    if files >= 3:
        s += 1.0
        why.append(f"{files} files mentioned")
    if text.count("?") >= 3:
        s += 0.5
        why.append("several questions")
    tier = "light" if s <= -1 else ("deep" if s >= 2 else "standard")
    return Decision(tier, s, why or ["no strong cue"])


def command(tool: str, tier: str, request: str) -> tuple[list, dict]:
    cfg = TIERS[tier]
    env = dict(os.environ)
    if tool == "codex":
        return ["codex", "--profile", cfg["codex_profile"], request], env
    if tool == "claude":
        env["MAX_THINKING_TOKENS"] = str(cfg["max_thinking_tokens"])
        return ["claude", request], env
    raise ValueError(tool)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="enough-route", description="Pick a reasoning tier for a request, then optionally launch the agent.")
    ap.add_argument("request")
    ap.add_argument("--run", choices=["codex", "claude"], help="launch this agent with the chosen tier")
    ap.add_argument("--tier", choices=list(TIERS), help="override the chosen tier")
    a = ap.parse_args(argv)
    d = score(a.request)
    tier = a.tier or d.tier
    print(f"tier: {tier}  (score {d.score:+.1f}: {'; '.join(d.reasons)})", file=sys.stderr)
    if not a.run:
        print(tier)
        return 0
    cmd, env = command(a.run, tier, a.request)
    if shutil.which(cmd[0]) is None:
        print(f"{cmd[0]} is not installed; would run: {' '.join(cmd[:-1])} '<request>'", file=sys.stderr)
        return 1
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
