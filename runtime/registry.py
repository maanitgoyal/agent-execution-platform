"""Tool definitions, registration and argument validation."""

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from runtime.schema import validate_arguments

CATEGORIES = ("async_io", "blocking_io", "cpu")


class ToolCancelled(Exception):
    pass


@dataclass
class RuntimeView:
    metrics_snapshot: Callable[[], Dict[str, Any]]
    job_status: Callable[[str], Optional[Dict[str, Any]]]


@dataclass
class ToolContext:
    stop: Any
    report_progress: Callable[[int, Optional[int]], None]
    deadline: Optional[float]
    analysis_delay: float
    runtime_view: Optional[RuntimeView] = None

    def remaining(self) -> Optional[float]:
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: Dict[str, Any]
    category: str
    handler: Callable[..., Any]
    timeout: Optional[float] = 30.0
    max_concurrent: int = 8
    supports_streaming: bool = False
    supports_cancellation: bool = True
    queue_timeout: Optional[float] = None
    read_only: bool = True
    idempotent: bool = True

    def list_entry(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "inputSchema": self.input_schema}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> ToolDef:
        if tool.category not in CATEGORIES:
            raise ValueError(f"unknown tool category: {tool.category}")
        if tool.max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        if tool.category == "cpu" and tool.supports_streaming:
            raise ValueError("process-pool tools cannot stream progress")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Optional[ToolDef]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def has_category(self, category: str) -> bool:
        return any(tool.category == category for tool in self._tools.values())

    def list_tools(self) -> List[Dict[str, Any]]:
        return [tool.list_entry() for tool in self._tools.values()]

    def validate_arguments(self, tool: ToolDef, arguments: Any) -> None:
        validate_arguments(tool.input_schema, arguments)
