"""Run a planned batch of tool calls through tool backends, concurrently where the plan allows."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from agent.metrics import AgentMetrics
from agent.models import ToolOutcome, ToolSpec
from agent.planner import DependencyError, PlannedCall, resolve
from agent.policy import Approver, Budget
from agent.tool_selector import ToolSelector
from mcp_bridge.schema_adapter import tool_spec_from_def
from runtime.async_calls import run_call
from runtime.protocol import ToolCall

Emit = Callable[[str, Dict[str, Any]], None]
Progress = Callable[[int, Optional[int]], None]


class ToolBackend:
    def specs(self) -> List[ToolSpec]:
        raise NotImplementedError

    async def invoke(self, spec: ToolSpec, arguments: Dict[str, Any], request_id: str, client_id: str,
                     on_progress: Progress) -> ToolOutcome:
        raise NotImplementedError


class LocalRuntimeBackend(ToolBackend):
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def specs(self) -> List[ToolSpec]:
        return [tool_spec_from_def(self.runtime.tools.get(name)) for name in self.runtime.tools.names()]

    async def invoke(self, spec, arguments, request_id, client_id, on_progress) -> ToolOutcome:
        loop = asyncio.get_running_loop()
        call = ToolCall(request_id, self.runtime.tools.get(spec.name), arguments, None)
        admitted: Dict[str, str] = {}

        def report(done: int, total: Optional[int] = None) -> None:
            loop.call_soon_threadsafe(on_progress, done, total)

        def remember(execution: Any) -> None:
            admitted["job"] = execution.record.request_id

        execution, outcome = await run_call(self.runtime, call, client_id, report, remember)
        timing = self.runtime.timing(execution) if execution is not None else {}
        return ToolOutcome(outcome.kind, outcome.value, outcome.message, job_id=admitted.get("job"),
                           queue_seconds=None if not timing else timing["queue_ms"] / 1000,
                           run_seconds=None if not timing else timing["run_ms"] / 1000)


@dataclass
class Batch:
    task_id: str
    selector: ToolSelector
    budget: Budget
    approver: Approver
    client_id: str
    emit: Emit
    gate: asyncio.Semaphore
    done: Dict[str, asyncio.Future] = field(default_factory=dict)


class ExecutionManager:
    def __init__(self, backends: Sequence[ToolBackend], metrics: Optional[AgentMetrics] = None) -> None:
        self.metrics = metrics or AgentMetrics()
        self.routes: Dict[str, ToolBackend] = {}
        self.catalog: List[ToolSpec] = []
        for backend in backends:
            for spec in backend.specs():
                if spec.name not in self.routes:
                    self.routes[spec.name] = backend
                    self.catalog.append(spec)

    async def run(self, task_id: str, plan: Sequence[PlannedCall], selector: ToolSelector, budget: Budget,
                  approver: Approver, client_id: str, emit: Emit) -> List[ToolOutcome]:
        batch = Batch(task_id, selector, budget, approver, client_id, emit,
                      asyncio.Semaphore(budget.policy.max_concurrent_calls))
        loop = asyncio.get_running_loop()
        jobs = []
        for call in plan:
            own = None
            if call.request.call_id not in batch.done:
                own = batch.done[call.request.call_id] = loop.create_future()
            jobs.append(self._run_one(batch, call, own))
        return list(await asyncio.gather(*jobs))

    async def _run_one(self, batch: Batch, call: PlannedCall, own: Optional[asyncio.Future]) -> ToolOutcome:
        try:
            outcome = await self._attempt(batch, call)
        except BaseException:
            if own is not None and not own.done():
                own.cancel()
            raise
        if own is not None:
            own.set_result(outcome)
        finished = {"call_id": call.request.call_id, "tool": call.request.name, "status": outcome.status,
                    "duration_seconds": round(outcome.duration, 4), "attempts": outcome.attempts,
                    "approval_status": outcome.approval_status}
        if outcome.queue_seconds is not None:
            finished["queue_seconds"] = round(outcome.queue_seconds, 4)
        if outcome.run_seconds is not None:
            finished["run_seconds"] = round(outcome.run_seconds, 4)
        if call.depends_on:
            finished["depends_on"] = call.depends_on
        batch.emit("tool_completed", finished)
        return outcome

    async def _attempt(self, batch: Batch, call: PlannedCall) -> ToolOutcome:
        request = call.request
        if call.rejection is not None:
            batch.emit("policy_decision", {"call_id": request.call_id, "tool": request.name,
                                           "allowed": False, "reason": call.rejection.reason})
            return self._refuse(call.rejection.reason, call.rejection.message)
        batch.emit("tool_selected", {"call_id": request.call_id, "tool": request.name, "depends_on": call.depends_on})
        results: Dict[str, ToolOutcome] = {}
        for name in call.depends_on:
            results[name] = await asyncio.shield(batch.done[name])
            if not results[name].ok:
                return self._refuse("dependency_failed", f"dependency {name} did not succeed")
        try:
            arguments = resolve(request.arguments, results)
        except DependencyError as problem:
            return self._refuse("invalid_dependency", str(problem))
        spec = batch.selector.specs[request.name]
        rejection = batch.selector.validate(spec, arguments)
        if rejection is not None:
            batch.emit("policy_decision", {"call_id": request.call_id, "tool": request.name,
                                           "allowed": False, "reason": rejection.reason})
            return self._refuse(rejection.reason, rejection.message)
        batch.emit("policy_decision", {"call_id": request.call_id, "tool": request.name, "allowed": True})
        approval_id = ""
        approval_status = ""
        if batch.budget.policy.needs_approval(spec):
            batch.emit("approval_requested", {"call_id": request.call_id, "tool": spec.name})
            allowed = await batch.approver(spec, arguments)
            approval_status = "approved" if allowed else "denied"
            if not allowed:
                outcome = self._refuse("approval_denied", f"{spec.name} needs approval and was not approved")
                outcome.approval_status = approval_status
                return outcome
        if not batch.budget.take_tool_call():
            return self._refuse("budget_exceeded", "the task used all of its tool calls")
        async with batch.gate:
            outcome = await self._invoke_with_retries(batch, spec, arguments, request.call_id)
        outcome.approval_status = approval_status
        outcome.approval_id = approval_id or None
        return outcome

    def _refuse(self, status: str, message: str) -> ToolOutcome:
        self.metrics.count("dependency_errors" if "dependency" in status else status)
        return ToolOutcome(status, error=message, attempts=0)

    async def _invoke_with_retries(self, batch: Batch, spec: ToolSpec, arguments: Dict[str, Any],
                                   call_id: str) -> ToolOutcome:
        backend = self.routes[spec.name]
        policy = batch.budget.policy

        def progress(done: int, total: Optional[int]) -> None:
            batch.emit("tool_progress", {"call_id": call_id, "tool": spec.name, "progress": done, "total": total})

        attempt = 0
        while True:
            attempt += 1
            request_id = f"{batch.task_id}/{call_id}" + (f"/retry{attempt - 1}" if attempt > 1 else "")
            batch.emit("tool_queued", {"call_id": call_id, "tool": spec.name, "attempt": attempt,
                                       "request_id": request_id})
            batch.emit("tool_started", {"call_id": call_id, "tool": spec.name, "attempt": attempt,
                                        "request_id": request_id})
            started = time.perf_counter()
            limit = batch.budget.remaining_time()
            if spec.timeout is not None:
                limit = min(limit, spec.timeout)
            try:
                if limit <= 0:
                    outcome = ToolOutcome("timeout", error="the task ran out of time")
                else:
                    outcome = await asyncio.wait_for(
                        backend.invoke(spec, arguments, request_id, batch.client_id, progress), limit)
            except asyncio.TimeoutError:
                outcome = ToolOutcome("timeout", error=f"{spec.name} did not finish in time")
            except Exception as problem:
                outcome = ToolOutcome("tool_error", error=f"tool backend failed: {type(problem).__name__}")
            outcome.duration = time.perf_counter() - started
            outcome.attempts = attempt
            self.metrics.tool_call(outcome.duration, outcome.status)
            delay = policy.backoff(attempt)
            if not policy.may_retry(spec, outcome, attempt) or batch.budget.remaining_time() <= delay:
                return outcome
            self.metrics.count("tool_retries")
            batch.emit("tool_retrying", {"call_id": call_id, "tool": spec.name, "status": outcome.status,
                                         "delay_seconds": round(delay, 3)})
            await asyncio.sleep(delay)
