"""Provider-neutral data passed between the agent's components."""

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
TIMED_OUT = "timed_out"
MAX_ITERATIONS = "max_iterations"
BUDGET_EXCEEDED = "budget_exceeded"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: Dict[str, Any]
    category: str = "unknown"
    read_only: bool = False
    idempotent: bool = False
    source: str = "local"
    timeout: Optional[float] = None
    remote_name: Optional[str] = None


@dataclass
class ToolCallRequest:
    call_id: str
    name: str
    arguments: Optional[Dict[str, Any]]
    parse_error: Optional[str] = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class ModelReply:
    text: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    usage: Optional[Usage] = None
    finish_reason: str = ""
    model: str = ""
    http_status: int = 200


@dataclass
class Message:
    role: str
    content: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None


@dataclass
class ToolOutcome:
    status: str
    value: Any = None
    error: str = ""
    duration: float = 0.0
    attempts: int = 1
    job_id: Optional[str] = None
    queue_seconds: Optional[float] = None
    run_seconds: Optional[float] = None
    approval_id: Optional[str] = None
    approval_status: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "success"


@dataclass
class AgentRequest:
    task: str
    model: Optional[str] = None
    max_iterations: Optional[int] = None
    client_id: str = "agent"
    approved_tools: List[str] = field(default_factory=list)
    task_id: str = field(default_factory=lambda: new_id("agt"))


@dataclass
class AgentResult:
    task_id: str
    status: str
    final_response: str
    iterations: int
    tool_calls: List[Dict[str, Any]]
    duration: float
    usage: Usage
    error: str = ""
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "final_response": self.final_response,
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "duration_seconds": round(self.duration, 3),
            "usage": {"input_tokens": self.usage.input_tokens, "output_tokens": self.usage.output_tokens,
                      "total_tokens": self.usage.total},
            "error": self.error,
            "provider": next((entry.get("provider") for entry in self.trace if entry.get("event") == "task_started"), ""),
            "model": next((entry.get("model") for entry in self.trace if entry.get("event") == "task_started"), ""),
        }
