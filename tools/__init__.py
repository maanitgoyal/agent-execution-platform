"""Build the tool registry for a server."""

import importlib
from typing import Iterable

from runtime.registry import ToolRegistry
from tools import agent_tools, portfolio, weather


def build_registry(tool_set: str, plugins: Iterable[str] = ()) -> ToolRegistry:
    registry = ToolRegistry()
    weather.register(registry)
    if tool_set in ("full", "agent"):
        portfolio.register(registry)
    if tool_set == "agent":
        agent_tools.register(registry)
    for module_name in plugins:
        module = importlib.import_module(module_name)
        register = getattr(module, "register", None)
        if not callable(register):
            raise ValueError(f"plugin {module_name} has no register(registry) function")
        register(registry)
    return registry
