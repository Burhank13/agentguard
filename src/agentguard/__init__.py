"""AgentGuard: a trust layer for AI agents that spend money."""

from importlib.metadata import version

# Single source of truth is `version` in pyproject.toml; read it from the installed package.
__version__ = version("agentguard")
