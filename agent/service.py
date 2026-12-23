"""Run, track, cancel and look up agent tasks for the HTTP servers."""

import asyncio
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent.approval import APPROVED, ApprovalStore
from agent.context_manager import AgentContext, ContextLimits
from agent.execution_manager import ExecutionManager, LocalRuntimeBackend, ToolBackend
from agent.metrics import AgentMetrics
from agent.model_adapter import ModelAdapter, build_model_adapter
from agent.models import AgentRequest, AgentResult, ToolSpec
from agent.orchestrator import AgentOrchestrator, EventSink
from agent.policy import AgentPolicy, Approver, allow_approval, deny_approval, policy_from_config


class AgentBusy(Exception):
    pass


class AgentService:
    def __init__(self, model: ModelAdapter, backends: Sequence[ToolBackend], policy: AgentPolicy,
                 max_tasks: int = 8, history_limit: int = 200, limits: Optional[ContextLimits] = None) -> None:
        self.metrics = AgentMetrics()
        self.policy = policy
        self.max_tasks = max_tasks
        self.history_limit = history_limit
        self.backends = list(backends)
        self.orchestrator = AgentOrchestrator(model, ExecutionManager(backends, self.metrics), policy,
                                              self.metrics, limits)
        self._lock = threading.Lock()
        self._active: Dict[str, Tuple[asyncio.AbstractEventLoop, asyncio.Task, AgentContext]] = {}
        self._history: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.approvals = ApprovalStore(policy.approval_ttl)
        self._events: Dict[str, EventSink] = {}

    def attach(self, runtime: Any) -> None:
        runtime.metric_sections["agents"] = self.metrics.snapshot

    async def run(self, request: AgentRequest, approver: Optional[Approver] = None,
                  on_event: Optional[EventSink] = None, stream_text: bool = False) -> AgentResult:
        with self._lock:
            busy = len(self._active) >= self.max_tasks or request.task_id in self._active
            if not busy:
                context = self.orchestrator.new_context(request)
                if on_event is not None:
                    self._events[request.task_id] = on_event
                task = asyncio.ensure_future(
                    self.orchestrator.run(request, approver or self._default_approver(request), on_event, context,
                                          stream_text))
                self._active[request.task_id] = (asyncio.get_running_loop(), task, context)
        if busy:
            self.metrics.count("tasks_rejected")
            raise AgentBusy("too many agent tasks are running")
        try:
            result = await task
        finally:
            with self._lock:
                self._active.pop(request.task_id, None)
                self._events.pop(request.task_id, None)
            self.approvals.cancel_task(request.task_id)
        self._remember(result)
        return result

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            entry = self._active.get(task_id)
        if entry is None:
            return False
        loop, task, _context = entry
        try:
            loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:
            return False
        self.approvals.cancel_task(task_id)
        return True

    def cancel_all(self) -> int:
        with self._lock:
            names = list(self._active)
        return sum(self.cancel(name) for name in names)

    def describe(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._active.get(task_id)
            if entry is None:
                return self._history.get(task_id)
            context = entry[2]
            return {"task_id": task_id, "status": "running", "trace": list(context.trace)}

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def close(self) -> None:
        self.cancel_all()
        for backend in self.backends:
            close = getattr(backend, "close", None)
            if close is not None:
                close()

    def _default_approver(self, request: AgentRequest) -> Approver:
        if self.policy.approval_mode == "development":
            return allow_approval
        if self.policy.approval_mode != "interactive":
            return deny_approval

        async def approver(spec: ToolSpec, arguments: Dict[str, Any]) -> bool:
            record = self.approvals.create(request.task_id, spec.name, arguments or {}, request.client_id)
            sink = self._events.get(request.task_id)
            if sink is not None:
                sink("approval_required", {"approval_id": record.approval_id, "tool": spec.name,
                                           "task_id": request.task_id})
            timeout = min(self.policy.approval_ttl, self.policy.timeout)
            decision = await self.approvals.wait(record, timeout)
            return decision == APPROVED and self.approvals.consume(record, request.task_id, spec.name, arguments or {})

        return approver

    def _remember(self, result: AgentResult) -> None:
        with self._lock:
            self._history[result.task_id] = dict(result.summary(), trace=result.trace)
            while len(self._history) > self.history_limit:
                self._history.popitem(last=False)


def build_agent_service(config: Any, runtime: Any) -> Optional[AgentService]:
    model = build_model_adapter(config)
    if model is None:
        return None
    backends: List[ToolBackend] = [LocalRuntimeBackend(runtime)]
    if config.mcp_servers:
        from mcp_bridge.client import connect_servers
        backends.extend(connect_servers(config.mcp_servers, config.mcp_connect_timeout, config.mcp_call_timeout))
    limits = ContextLimits(max_tokens=config.agent_context_tokens,
                           reserve_output_tokens=config.agent_reserve_output_tokens)
    service = AgentService(model, backends, policy_from_config(config), config.agent_max_tasks, limits=limits)
    service.attach(runtime)
    return service
