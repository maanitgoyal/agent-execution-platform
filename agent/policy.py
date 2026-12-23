"""Runtime-enforced safety rules for agent tasks. Nothing the model says can change these."""

import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Optional

from agent.models import ToolOutcome, ToolSpec, Usage

TRANSIENT_STATUSES = ("rejected", "queue_timeout", "connection")
Approver = Callable[[ToolSpec, Dict[str, Any]], Awaitable[bool]]


@dataclass
class AgentPolicy:
    max_iterations: int = 8
    max_tool_calls: int = 20
    max_concurrent_calls: int = 4
    token_budget: int = 0
    timeout: float = 300.0
    model_timeout: float = 60.0
    model_retries: int = 2
    max_retries: int = 2
    retry_backoff: float = 0.2
    retry_backoff_limit: float = 2.0
    allowed_tools: Optional[FrozenSet[str]] = None
    denied_tools: FrozenSet[str] = field(default_factory=frozenset)
    approval: str = "writes"
    approval_mode: str = "required"
    approval_ttl: float = 120.0

    def permits(self, spec: ToolSpec) -> bool:
        if spec.name in self.denied_tools:
            return False
        return self.allowed_tools is None or spec.name in self.allowed_tools

    def needs_approval(self, spec: ToolSpec) -> bool:
        if self.approval == "all":
            return True
        return self.approval == "writes" and not spec.read_only

    def may_retry(self, spec: ToolSpec, outcome: ToolOutcome, attempt: int) -> bool:
        if attempt > self.max_retries or outcome.status not in TRANSIENT_STATUSES:
            return False
        return spec.read_only or spec.idempotent

    def backoff(self, attempt: int) -> float:
        return min(self.retry_backoff_limit, self.retry_backoff * (2 ** (attempt - 1)))


def policy_from_config(config: Any) -> AgentPolicy:
    allowed = frozenset(config.agent_allow_tools) if config.agent_allow_tools else None
    return AgentPolicy(
        max_iterations=config.agent_max_iterations,
        max_tool_calls=config.agent_max_tool_calls,
        max_concurrent_calls=config.agent_concurrency,
        token_budget=config.agent_token_budget,
        timeout=config.agent_timeout,
        model_timeout=config.llm_timeout,
        max_retries=config.agent_max_retries,
        allowed_tools=allowed,
        denied_tools=frozenset(config.agent_deny_tools),
        approval=config.agent_approval,
        approval_mode=config.agent_approval_mode,
        approval_ttl=config.agent_approval_ttl,
    )


async def deny_approval(spec: ToolSpec, arguments: Dict[str, Any]) -> bool:
    return False

async def allow_approval(spec: ToolSpec, arguments: Dict[str, Any]) -> bool:
    return True

def approve_listed(names: Any) -> Approver:
    """Untrusted names are ignored. Kept so old callers do not crash."""
    return deny_approval


class Budget:
    def __init__(self, policy: AgentPolicy, max_iterations: Optional[int] = None) -> None:
        self.policy = policy
        limit = policy.max_iterations
        self.max_iterations = min(limit, max_iterations) if max_iterations else limit
        self.deadline = time.monotonic() + policy.timeout
        self.iterations = 0
        self.tool_calls = 0
        self.usage = Usage()

    def remaining_time(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def out_of_time(self) -> bool:
        return time.monotonic() >= self.deadline

    def out_of_tokens(self) -> bool:
        return self.policy.token_budget > 0 and self.usage.total >= self.policy.token_budget

    def record_usage(self, usage: Usage) -> bool:
        self.usage.add(usage)
        return self.out_of_tokens()

    def iterations_left(self) -> bool:
        return self.iterations < self.max_iterations

    def take_tool_call(self) -> bool:
        if self.tool_calls >= self.policy.max_tool_calls:
            return False
        self.tool_calls += 1
        return True
