"""Decide which tools the model may see and whether each requested call is acceptable."""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from agent.models import ToolCallRequest, ToolSpec
from agent.policy import AgentPolicy
from runtime.schema import validate_arguments


@dataclass
class Rejection:
    reason: str
    message: str


class ToolSelector:
    def __init__(self, specs: Iterable[ToolSpec], policy: AgentPolicy) -> None:
        self.policy = policy
        self.specs: Dict[str, ToolSpec] = {}
        for spec in specs:
            self.specs.setdefault(spec.name, spec)

    def offered(self) -> List[ToolSpec]:
        return [self.specs[name] for name in sorted(self.specs) if self.policy.permits(self.specs[name])]

    def check(self, request: ToolCallRequest) -> Optional[Rejection]:
        spec = self.specs.get(request.name)
        if spec is None:
            return Rejection("unknown_tool", f"unknown tool: {request.name}")
        if not self.policy.permits(spec):
            return Rejection("not_permitted", f"tool not permitted: {request.name}")
        if request.parse_error:
            return Rejection("invalid_arguments", request.parse_error)
        return None

    def validate(self, spec: ToolSpec, arguments: Any) -> Optional[Rejection]:
        try:
            validate_arguments(spec.input_schema, arguments)
        except ValueError as problem:
            return Rejection("invalid_arguments", str(problem))
        return None
