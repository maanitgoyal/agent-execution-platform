"""The agent loop: ask the model, run the tools it picks through the runtime, repeat until it answers."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent.context_manager import AgentContext, ContextLimitError, ContextLimits, redact
from agent.execution_manager import ExecutionManager
from agent.metrics import AgentMetrics
from agent.model_adapter import ModelAdapter, ModelError
from agent.models import (BUDGET_EXCEEDED, CANCELLED, COMPLETED, FAILED, MAX_ITERATIONS, TIMED_OUT, AgentRequest,
                          AgentResult, ModelReply, ToolOutcome, Usage)
from agent.planner import build_plan
from agent.policy import AgentPolicy, Approver, Budget, deny_approval
from agent.tool_selector import ToolSelector

logger = logging.getLogger("agent")
EventSink = Callable[[str, Dict[str, Any]], None]


@dataclass
class TaskRun:
    request: AgentRequest
    context: AgentContext
    budget: Budget
    selector: ToolSelector
    approver: Approver
    emit: EventSink
    on_text: Optional[Callable[[str], None]]
    calls: List[Dict[str, Any]] = field(default_factory=list)
    model_requests: int = 0


class AgentOrchestrator:
    def __init__(self, model: ModelAdapter, execution: ExecutionManager, policy: AgentPolicy,
                 metrics: Optional[AgentMetrics] = None, limits: Optional[ContextLimits] = None) -> None:
        self.model = model
        self.execution = execution
        self.policy = policy
        self.metrics = metrics or execution.metrics
        self.limits = limits or ContextLimits()

    def new_context(self, request: AgentRequest) -> AgentContext:
        return AgentContext(request.task_id, request.task, self.limits)

    async def run(self, request: AgentRequest, approver: Optional[Approver] = None,
                  on_event: Optional[EventSink] = None, context: Optional[AgentContext] = None,
                  stream_text: bool = False) -> AgentResult:
        started = time.perf_counter()
        context = context or self.new_context(request)
        in_flight: Dict[str, str] = {}

        def emit(kind: str, data: Dict[str, Any]) -> None:
            if kind == "tool_selected":
                in_flight[data["call_id"]] = data["tool"]
            elif kind == "tool_completed":
                in_flight.pop(data["call_id"], None)
            context.record(kind, data)
            if on_event is not None:
                on_event(kind, dict(data, task_id=request.task_id))

        def text(piece: str) -> None:
            on_event("text_delta", {"task_id": request.task_id, "text": piece})

        run = TaskRun(request, context, Budget(self.policy, request.max_iterations),
                      ToolSelector(self.execution.catalog, self.policy),
                      approver or deny_approval, emit,
                      text if stream_text and on_event is not None else None)
        self.metrics.task_started()
        emit("task_started", {"max_iterations": run.budget.max_iterations,
                              "tools": [spec.name for spec in run.selector.offered()],
                              "provider": getattr(self.model, "provider", ""),
                              "model": request.model or self.model.model,
                              "requester": request.client_id})
        emit("context_prepared", {"task_id": request.task_id, "messages": len(context.messages),
                                  "tools_offered": len(run.selector.offered())})
        try:
            status, final, error = await asyncio.wait_for(self._loop(run), timeout=run.budget.remaining_time())
        except asyncio.TimeoutError:
            status, final, error = TIMED_OUT, "", "the task ran out of time"
        except asyncio.CancelledError:
            status, final, error = CANCELLED, "", "the task was cancelled"
        except ContextLimitError as problem:
            status, final, error = FAILED, "", str(problem)
        except ModelError as problem:
            status, final, error = FAILED, "", f"model error ({problem.kind}): {problem}"
        except Exception:
            logger.exception("agent task %s failed", request.task_id)
            status, final, error = FAILED, "", "internal error"
        for call_id, tool in in_flight.items():
            run.calls.append({"call_id": call_id, "tool": tool, "iteration": run.budget.iterations,
                              "status": "cancelled", "error": error})
        duration = time.perf_counter() - started
        context.status = status
        budget = run.budget
        self.metrics.task_finished(status, duration, len(run.calls), budget.iterations, budget.usage.total)
        emit("final_response", {"status": status, "final_response": final, "error": error})
        return AgentResult(request.task_id, status, final, budget.iterations, run.calls, duration, budget.usage,
                           error, context.trace)

    async def _loop(self, run: TaskRun) -> Tuple[str, str, str]:
        budget = run.budget
        budget_hit = False
        while True:
            if budget.out_of_tokens():
                reason = "the task used its token budget"
                run.context.record("budget_exceeded", {"reason": reason, "tokens": run.budget.usage.total})
                return BUDGET_EXCEEDED, "", reason
            if not budget.iterations_left():
                return MAX_ITERATIONS, "", f"stopped after {budget.max_iterations} iterations without a final answer"
            budget.iterations += 1
            reply = await self._ask_model(run)
            run.context.add_assistant(reply)
            if run.budget.out_of_tokens():
                reason = "the task used its token budget"
                run.context.record("budget_exceeded", {"reason": reason, "tokens": run.budget.usage.total})
                return BUDGET_EXCEEDED, "", reason
            if not reply.tool_calls:
                if not reply.text.strip():
                    raise ModelError("the model returned an empty reply", "invalid_response")
                return (BUDGET_EXCEEDED if budget_hit else COMPLETED), reply.text, ""
            plan = build_plan(reply.tool_calls, run.selector)
            outcomes = await self.execution.run(run.request.task_id, plan, run.selector, budget, run.approver,
                                                run.request.client_id, run.emit)
            for planned, outcome in zip(plan, outcomes):
                run.context.add_tool_result(planned.request, outcome)
                budget_hit = budget_hit or outcome.status == "budget_exceeded"
                run.calls.append(call_summary(planned, outcome, budget.iterations))
                run.context.record("tool_result", {"call_id": planned.request.call_id,
                                                   "arguments": redact(planned.request.arguments),
                                                   "status": outcome.status, "job_id": outcome.job_id})

    async def _ask_model(self, run: TaskRun) -> ModelReply:
        budget = run.budget
        tools = run.selector.offered() if budget.tool_calls < self.policy.max_tool_calls else []
        attempt = 0
        while True:
            attempt += 1
            run.model_requests += 1
            request_id = f"{run.request.task_id}.m{run.model_requests}"
            window = run.context.window(tools)
            estimated_input = estimate_usage(window, tools, ModelReply()).input_tokens
            idle_timeout = bool(getattr(self.model, "request_timeout_is_idle", False))
            limit = min(self.policy.model_timeout, budget.remaining_time())
            run.emit("model_request", {"request_id": request_id, "iteration": budget.iterations,
                                       "tools_offered": len(tools), "task_id": run.request.task_id,
                                       "provider": getattr(self.model, "provider", ""),
                                       "model": run.request.model or self.model.model,
                                       "estimated_input_tokens": estimated_input,
                                       "started_at": time.time(),
                                       "timeout_seconds": limit,
                                       "timeout_kind": "idle" if idle_timeout else "total",
                                       "stream": idle_timeout or run.on_text is not None})
            started = time.perf_counter()
            wait = budget.remaining_time() if idle_timeout else limit
            try:
                reply = await asyncio.wait_for(
                    self.model.complete(window, tools, run.request.model, run.on_text, limit), wait)
            except asyncio.TimeoutError:
                self.model.abort()
                problem = ModelError("the model did not answer in time", "timeout")
            except asyncio.CancelledError:
                self.model.abort()
                raise
            except ModelError as error:
                problem = error
            else:
                self.metrics.model_request(time.perf_counter() - started, failed=False)
                usage = reply.usage if reply.usage is not None else estimate_usage(window, tools, reply)
                budget.record_usage(usage)
                run.emit("model_response", {"request_id": request_id,
                                            "tool_calls": [call.name for call in reply.tool_calls],
                                            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                                            "estimated_input_tokens": estimated_input,
                                            "duration_seconds": round(time.perf_counter() - started, 4),
                                            "provider": getattr(self.model, "provider", ""),
                                            "model": reply.model or run.request.model or self.model.model,
                                            "estimated": reply.usage is None,
                                            "http_status": reply.http_status,
                                            "finish_reason": reply.finish_reason,
                                            "cancelled": False,
                                            "completion": "empty" if not reply.text.strip() and not reply.tool_calls else "ok"})
                return reply
            self.metrics.model_request(time.perf_counter() - started, failed=True)
            run.emit("model_error", {"request_id": request_id, "kind": problem.kind, "retryable": problem.retryable,
                                     "duration_seconds": round(time.perf_counter() - started, 4),
                                     "provider": getattr(self.model, "provider", ""),
                                     "model": run.request.model or self.model.model,
                                     "http_status": problem.status, "exception_type": type(problem).__name__,
                                     "timeout": problem.kind == "timeout",
                                     "timeout_kind": "idle" if idle_timeout else "total",
                                     "cancelled": problem.kind == "timeout",
                                     "estimated_input_tokens": estimated_input})
            delay = self.policy.backoff(attempt)
            if not problem.retryable or attempt > self.policy.model_retries or budget.remaining_time() <= delay:
                raise problem
            self.metrics.count("model_retries")
            await asyncio.sleep(delay)


def call_summary(planned: Any, outcome: ToolOutcome, iteration: int) -> Dict[str, Any]:
    summary = {"call_id": planned.request.call_id, "tool": planned.request.name, "iteration": iteration,
               "status": outcome.status, "duration_seconds": round(outcome.duration, 4),
               "attempts": outcome.attempts}
    if planned.depends_on:
        summary["depends_on"] = planned.depends_on
    if outcome.error:
        summary["error"] = outcome.error
    if outcome.job_id:
        summary["job_id"] = outcome.job_id
    if outcome.approval_status:
        summary["approval_status"] = outcome.approval_status
    if outcome.approval_id:
        summary["approval_id"] = outcome.approval_id
    if outcome.queue_seconds is not None:
        summary["queue_seconds"] = round(outcome.queue_seconds, 4)
    if outcome.run_seconds is not None:
        summary["run_seconds"] = round(outcome.run_seconds, 4)
    return summary


def estimate_usage(messages: Any, tools: Any, reply: ModelReply) -> Usage:
    from agent.context_manager import estimate_tokens, message_tokens, tool_tokens
    incoming = sum(message_tokens(message) for message in messages) + tool_tokens(tools)
    outgoing = estimate_tokens(reply.text) + sum(estimate_tokens(call.name) + estimate_tokens(str(call.arguments or {}))
                                                for call in reply.tool_calls)
    return Usage(incoming, outgoing)
