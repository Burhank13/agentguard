"""The demo world: a fake merchant, its web pages and the scenarios that run against them.

Nothing here is part of the trust layer. It exists so the agent has something to shop at.

`SCENARIO_NAMES` lives here, apart from the scenarios themselves, so the CLI can list them
without importing the agent and the Anthropic SDK (seconds of start-up on every command).
"""

# Not a scenario but a whole evaluation: it has its own options (see demo/evaluation.py).
REDTEAM = "redteam"

SCENARIO_NAMES = ("happy", "injection", "approval", "freeze", "tamper")
