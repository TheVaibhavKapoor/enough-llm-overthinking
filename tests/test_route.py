from enough import route


def test_small_edits_go_light_and_debugging_goes_deep():
    assert route.score("rename foo to bar in utils.py").tier == "light"
    assert route.score("fix the typo in the README").tier == "light"
    d = route.score("Why does the cache test fail intermittently on CI? It looks like a race between the "
                    "writer and the eviction thread.\nTraceback (most recent call last):\n  File \"cache.py\"")
    assert d.tier == "deep" and any("stack trace" in r for r in d.reasons)
    assert route.score("Add a --verbose flag to the CLI and print the config it loaded").tier == "standard"


def test_commands_carry_the_tier_setting():
    cmd, env = route.command("codex", "light", "x")
    assert cmd == ["codex", "--profile", "light", "x"]
    cmd, env = route.command("claude", "deep", "x")
    assert cmd == ["claude", "x"] and env["MAX_THINKING_TOKENS"] == "32000"
