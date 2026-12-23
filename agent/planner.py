"""Turn one model reply into a validated plan of tool calls with explicit dependencies.

A call depends on another only when one of its argument values is {"$ref": "<call id>"} with an
optional "path" such as "result.items.0". Dependencies are found structurally, never by matching words.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from agent.models import ToolCallRequest, ToolOutcome
from agent.tool_selector import Rejection, ToolSelector

REFERENCE_KEYS = ({"$ref"}, {"$ref", "path"})


class DependencyError(Exception):
    pass


@dataclass
class PlannedCall:
    request: ToolCallRequest
    depends_on: List[str] = field(default_factory=list)
    rejection: Optional[Rejection] = None


def is_reference(value: Any) -> bool:
    return isinstance(value, dict) and set(value) in REFERENCE_KEYS and isinstance(value["$ref"], str)

def find_references(value: Any) -> List[str]:
    if is_reference(value):
        return [value["$ref"]]
    found: List[str] = []
    if isinstance(value, dict):
        for item in value.values():
            found.extend(find_references(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(find_references(item))
    return found

def build_plan(requests: Sequence[ToolCallRequest], selector: ToolSelector) -> List[PlannedCall]:
    plan: List[PlannedCall] = []
    seen = set()
    for request in requests:
        if request.call_id in seen:
            plan.append(PlannedCall(request, rejection=Rejection("duplicate_call_id",
                                                                 f"duplicate call id: {request.call_id}")))
            continue
        seen.add(request.call_id)
        references = sorted(set(find_references(request.arguments))) if request.arguments else []
        plan.append(PlannedCall(request, references, selector.check(request)))
    for call in plan:
        missing = [name for name in call.depends_on if name not in seen]
        if call.rejection is None and missing:
            call.rejection = Rejection("invalid_dependency", "unknown dependency: " + ", ".join(missing))
    reject_cycles(plan)
    return plan

def reject_cycles(plan: List[PlannedCall]) -> None:
    pending = {call.request.call_id: call for call in plan if call.rejection is None}
    finished = {call.request.call_id for call in plan if call.rejection is not None}
    progress = True
    while pending and progress:
        progress = False
        for name, call in list(pending.items()):
            if all(dependency in finished for dependency in call.depends_on):
                finished.add(name)
                del pending[name]
                progress = True
    for call in pending.values():
        call.rejection = Rejection("invalid_dependency", "dependency cycle involving " + call.request.call_id)

def extract(value: Any, path: str) -> Any:
    for part in [piece for piece in path.split(".") if piece]:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.lstrip("-").isdigit() and -len(value) <= int(part) < len(value):
            value = value[int(part)]
        else:
            raise DependencyError(f"result has no field {path!r}")
    return value

def resolve(value: Any, results: Dict[str, ToolOutcome]) -> Any:
    if is_reference(value):
        return extract(results[value["$ref"]].value, value.get("path", ""))
    if isinstance(value, dict):
        return {key: resolve(item, results) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, results) for item in value]
    return value
