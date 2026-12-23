"""Connect validation, scheduling, execution, lifecycle tracking and metrics for one server."""

import asyncio
import concurrent.futures
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from support.python.student_tools import Cancelled

from runtime.config import ServerConfig
from runtime.executor import ToolExecutor
from runtime.lifecycle import LifecycleManager, RequestRecord, RequestState
from runtime.metrics import Metrics
from runtime.process_pool import WorkerLost, WorkerTerminated
from runtime.protocol import ToolCall
from runtime.registry import RuntimeView, ToolCancelled, ToolRegistry
from runtime.scheduler import QueueCancelled, QueueFull, Scheduler, SchedulerClosed, SchedulerEntry

logger = logging.getLogger("runtime")

FINAL_STATES = {
    "success": RequestState.COMPLETED,
    "tool_error": RequestState.FAILED,
    "cancelled": RequestState.CANCELLED,
}
STOP_STATES = {
    "timed_out": RequestState.TIMED_OUT,
    "cancelled": RequestState.CANCELLED,
    "disconnected": RequestState.CANCELLED,
    "shutdown": RequestState.CANCELLED,
}
STOP_MESSAGES = {
    "timed_out": "execution timed out",
    "cancelled": "request cancelled",
    "disconnected": "client disconnected",
    "shutdown": "server is shutting down",
}


class Rejected(Exception):
    pass


@dataclass
class Outcome:
    kind: str
    value: Any = None
    message: str = ""


class Execution:
    def __init__(self, call: ToolCall, record: RequestRecord, client_id: str) -> None:
        self.call = call
        self.record = record
        self.client_id = client_id
        self.entry: Optional[SchedulerEntry] = None
        self.stop: Any = None
        self.future: Optional[concurrent.futures.Future] = None
        self.run_deadline: Optional[float] = None
        self.queue_ends_at_deadline = False
        self.kill_timer: Optional[threading.Timer] = None
        self._settled = False
        self._stop_listeners: List[Callable[[], None]] = []
        self._stop_announced = False
        self._lock = threading.Lock()

    @property
    def streaming(self) -> bool:
        return self.call.streaming

    def on_stop(self, listener: Callable[[], None]) -> None:
        with self._lock:
            if not self._stop_announced:
                self._stop_listeners.append(listener)
                return
        listener()

    def announce_stop(self) -> None:
        with self._lock:
            self._stop_announced = True
            listeners, self._stop_listeners = self._stop_listeners, []
        for listener in listeners:
            listener()

    def claim_settlement(self) -> bool:
        with self._lock:
            if self._settled:
                return False
            self._settled = True
            timer, self.kill_timer = self.kill_timer, None
        if timer is not None:
            timer.cancel()
        return True

    def arm_kill_timer(self, delay: float, action: Callable[["Execution"], None]) -> None:
        with self._lock:
            if self._settled or self.kill_timer is not None:
                return
            self.kill_timer = threading.Timer(delay, action, (self,))
            self.kill_timer.daemon = True
            self.kill_timer.start()


def stopped_outcome(reason: str) -> Outcome:
    if reason == "disconnected":
        return Outcome("abandoned", message=STOP_MESSAGES[reason])
    if reason == "timed_out":
        return Outcome("timeout", message=STOP_MESSAGES[reason])
    return Outcome("cancelled", message=STOP_MESSAGES[reason])


class Runtime:
    def __init__(self, config: ServerConfig, tools: ToolRegistry) -> None:
        self.config = config
        self.tools = tools
        self.metrics = Metrics()
        self.lifecycle = LifecycleManager()
        self.scheduler = Scheduler(
            config.max_concurrent, config.max_queue, config.max_per_client, config.schedule_policy,
            pool_limits={"cpu": config.process_workers},
        )
        cpu_tools = [tools.get(name) for name in tools.names() if tools.get(name).category == "cpu"]
        preload = tuple(sorted({tool.handler.__module__ for tool in cpu_tools}))
        self.executor = ToolExecutor(config.thread_workers, config.process_workers, preload)
        self.view = RuntimeView(metrics_snapshot=self.metrics_snapshot, job_status=self.lifecycle.describe)
        self._lock = threading.Lock()
        self._running: Dict[str, Execution] = {}
        self._by_client: Dict[Tuple[str, Any], Execution] = {}
        self.metric_sections: Dict[str, Callable[[], Dict[str, Any]]] = {}

    def admit(self, call: ToolCall, client_id: str) -> Execution:
        record = self.lifecycle.create(client_id, call.tool.name, time.monotonic() + self.config.request_timeout)
        execution = Execution(call, record, client_id)
        self.metrics.request_received(call.tool.name)
        pool = "cpu" if call.tool.category == "cpu" else None
        try:
            execution.entry = self.scheduler.submit(
                record.request_id, client_id, call.tool.name, call.tool.max_concurrent, pool
            )
        except (QueueFull, SchedulerClosed) as problem:
            record.transition(RequestState.FAILED, "rejected: " + str(problem))
            self.lifecycle.settle(record)
            self.metrics.request_rejected(call.tool.name)
            raise Rejected(str(problem)) from problem
        record.transition(RequestState.QUEUED)
        with self._lock:
            self._by_client[(client_id, call.request_id)] = execution
        return execution

    def queue_budget(self, execution: Execution) -> float:
        until_deadline = execution.record.deadline - time.monotonic()
        execution.queue_ends_at_deadline = until_deadline < self._queue_limit(execution)
        return max(0.0, min(self._queue_limit(execution), until_deadline))

    def execution_budget(self, execution: Execution) -> float:
        if execution.run_deadline is not None:
            return max(0.0, execution.run_deadline - time.monotonic())
        return max(0.0, min(self._execution_limit(execution), execution.record.deadline - time.monotonic()))

    def wait_for_grant(self, execution: Execution) -> Optional[Outcome]:
        try:
            execution.entry.grant.result(timeout=self.queue_budget(execution))
        except concurrent.futures.TimeoutError:
            return self.queue_expired(execution)
        except (QueueCancelled, SchedulerClosed) as problem:
            return self.grant_failed(execution, problem)
        return None

    def queue_expired(self, execution: Execution) -> Outcome:
        if not self.scheduler.withdraw(execution.entry, None) and execution.entry.granted:
            self.scheduler.release(execution.entry)
        if execution.queue_ends_at_deadline:
            message = "request deadline passed while queued"
        else:
            message = "queue wait timed out"
        self._finalize(execution, RequestState.TIMED_OUT, message)
        return Outcome("queue_timeout", message=message)

    def grant_failed(self, execution: Execution, problem: BaseException) -> Outcome:
        if isinstance(problem, QueueCancelled):
            reason = execution.record.stop_reason or "cancelled"
            self._finalize(execution, STOP_STATES[reason], STOP_MESSAGES[reason] + " while queued")
            return stopped_outcome(reason)
        self._finalize(execution, RequestState.CANCELLED, "server is shutting down")
        return Outcome("rejected", message="server is shutting down")

    def start(
        self,
        execution: Execution,
        report_progress: Callable[[int, Optional[int]], None],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> Optional[Outcome]:
        tool = execution.call.tool
        record = execution.record
        now = time.monotonic()
        if now >= record.deadline:
            self.scheduler.release(execution.entry)
            self._finalize(execution, RequestState.TIMED_OUT, "request deadline passed before start")
            return Outcome("timeout", message="request deadline passed before start")
        if record.stop_reason is not None or not record.transition(RequestState.RUNNING):
            return self._stopped_before_start(execution)
        try:
            execution.stop = self.executor.new_stop_signal(tool)
        except (RuntimeError, OSError):
            return self._failed_to_start(execution)
        if record.stop_reason is not None:
            return self._stopped_before_start(execution)
        execution.run_deadline = min(now + self._execution_limit(execution), record.deadline)
        context = self.executor.make_context(
            tool, execution.stop, report_progress, execution.run_deadline, self.config.analysis_delay, self.view
        )
        self.metrics.execution_started()
        with self._lock:
            self._running[record.request_id] = execution
        try:
            future = self.executor.submit(tool, execution.call.arguments, context, loop)
        except (RuntimeError, OSError):
            with self._lock:
                self._running.pop(record.request_id, None)
            self.metrics.execution_finished()
            return self._failed_to_start(execution)
        execution.future = future
        future.add_done_callback(lambda _done: self.settle_worker(execution))
        if record.stop_reason is not None:
            self._signal_stop(execution)
        return None

    def wait_for_result(self, execution: Execution) -> Outcome:
        woken = threading.Event()
        execution.future.add_done_callback(lambda _done: woken.set())
        execution.on_stop(woken.set)
        woken.wait(self.execution_budget(execution))
        return self.after_wait(execution)

    def after_wait(self, execution: Execution) -> Outcome:
        if execution.future.done():
            return self.finish_wait(execution)
        if execution.record.stop_reason is not None:
            return stopped_outcome(execution.record.stop_reason)
        return self.expire(execution)

    def finish_wait(self, execution: Execution) -> Outcome:
        self.settle_worker(execution)
        if execution.record.stop_reason is not None:
            return stopped_outcome(execution.record.stop_reason)
        return self.outcome_from_future(execution)

    def expire(self, execution: Execution) -> Outcome:
        if execution.future.done():
            return self.finish_wait(execution)
        if not self.request_stop(execution, "timed_out") and execution.record.stop_reason is None:
            return self.finish_wait(execution)
        return stopped_outcome(execution.record.stop_reason)

    def cancel(self, execution: Execution, reason: str = "cancelled") -> bool:
        if execution.future is not None and execution.future.done():
            self.settle_worker(execution)
        return self.request_stop(execution, reason)

    def cancel_by_client(self, client_id: str, request_id: Any) -> bool:
        with self._lock:
            execution = self._by_client.get((client_id, request_id))
        return execution is not None and self.cancel(execution, "cancelled")

    def request_stop(self, execution: Execution, reason: str) -> bool:
        if not execution.record.request_stop(reason):
            return False
        execution.announce_stop()
        entry = execution.entry
        if entry is not None and self.scheduler.withdraw(entry, QueueCancelled(reason)):
            return True
        self._signal_stop(execution)
        return True

    def settle_worker(self, execution: Execution) -> None:
        if execution.future is None or not execution.future.done() or not execution.claim_settlement():
            return
        with self._lock:
            self._running.pop(execution.record.request_id, None)
        self.metrics.execution_finished()
        self.executor.release_stop_signal(execution.stop)
        self.scheduler.release(execution.entry)
        outcome = self.outcome_from_future(execution)
        reason = execution.record.stop_reason
        if reason is None:
            self._finalize(execution, FINAL_STATES[outcome.kind], outcome.message or None)
            return
        message = STOP_MESSAGES[reason]
        if not execution.future.cancelled() and isinstance(execution.future.exception(), WorkerTerminated):
            message += " and its worker process was terminated"
        self._finalize(execution, STOP_STATES[reason], message)

    def outcome_from_future(self, execution: Execution) -> Outcome:
        future = execution.future
        if future.cancelled():
            return Outcome("cancelled", message="request cancelled")
        problem = future.exception()
        if problem is None:
            return Outcome("success", value=future.result())
        if isinstance(problem, (Cancelled, ToolCancelled, asyncio.CancelledError)):
            return Outcome("cancelled", message="request cancelled")
        if isinstance(problem, (ValueError, ArithmeticError)):
            return Outcome("tool_error", message=str(problem))
        if isinstance(problem, WorkerLost):
            return Outcome("tool_error", message=str(problem))
        logger.warning(json.dumps({
            "event": "tool_crashed",
            "request_id": execution.record.request_id,
            "tool": execution.call.tool.name,
            "error_type": type(problem).__name__,
        }))
        return Outcome("tool_error", message="tool failed unexpectedly")

    def timing(self, execution: Execution) -> Dict[str, Any]:
        record = execution.record
        now = time.perf_counter()
        queue_end = record.started_at or record.completed_at or now
        run_end = record.completed_at or now
        return {
            "job_id": record.request_id,
            "queue_ms": round((queue_end - (record.queued_at or queue_end)) * 1000, 3),
            "run_ms": round((run_end - record.started_at) * 1000, 3) if record.started_at else 0.0,
        }

    def running_count(self) -> int:
        with self._lock:
            return len(self._running)

    def metrics_snapshot(self) -> Dict[str, Any]:
        snapshot = self.metrics.snapshot()
        snapshot["scheduler"] = self.scheduler.snapshot()
        snapshot["executor"] = self.executor.snapshot()
        snapshot["lifecycle"] = {"active": self.lifecycle.active_count(), "recent": self.lifecycle.recent(10)}
        for name, section in list(self.metric_sections.items()):
            snapshot[name] = section()
        return snapshot

    def shutdown(self, grace: Optional[float] = None) -> int:
        grace = self.config.shutdown_grace if grace is None else grace
        self.scheduler.close()
        self._wait_for_running(grace)
        for execution in self._running_snapshot():
            self.request_stop(execution, "shutdown")
        self._wait_for_running(self.config.cancel_grace + 1.0)
        stuck = self.running_count()
        if stuck:
            logger.warning(json.dumps({"event": "shutdown_with_running_threads", "count": stuck}))
        self.executor.shutdown(wait=stuck == 0)
        return stuck

    def _queue_limit(self, execution: Execution) -> float:
        tool_limit = execution.call.tool.queue_timeout
        return self.config.queue_timeout if tool_limit is None else min(tool_limit, self.config.queue_timeout)

    def _execution_limit(self, execution: Execution) -> float:
        tool_limit = execution.call.tool.timeout
        return self.config.execution_timeout if tool_limit is None else min(tool_limit, self.config.execution_timeout)

    def _signal_stop(self, execution: Execution) -> None:
        if execution.stop is not None:
            try:
                execution.stop.set()
            except (OSError, TypeError, ValueError):
                pass
        future = execution.future
        if future is None:
            return
        future.cancel()
        if execution.call.tool.category == "cpu" and not future.done():
            execution.arm_kill_timer(self.config.cancel_grace, self._terminate_worker)

    def _terminate_worker(self, execution: Execution) -> None:
        future = execution.future
        if future is None or future.done() or not self.executor.terminate(future):
            return
        self.metrics.worker_terminated()
        logger.warning(json.dumps({
            "event": "worker_terminated",
            "request_id": execution.record.request_id,
            "tool": execution.call.tool.name,
        }))

    def _stopped_before_start(self, execution: Execution) -> Outcome:
        self.executor.release_stop_signal(execution.stop)
        self.scheduler.release(execution.entry)
        reason = execution.record.stop_reason or "cancelled"
        self._finalize(execution, STOP_STATES[reason], STOP_MESSAGES[reason] + " before start")
        return stopped_outcome(reason)

    def _running_snapshot(self) -> List[Execution]:
        with self._lock:
            return list(self._running.values())

    def _wait_for_running(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self.running_count() and time.monotonic() < deadline:
            time.sleep(0.02)

    def _failed_to_start(self, execution: Execution) -> Outcome:
        self.executor.release_stop_signal(execution.stop)
        self.scheduler.release(execution.entry)
        self._finalize(execution, RequestState.FAILED, "tool could not be started")
        return Outcome("rejected", message="tool could not be started")

    def _finalize(self, execution: Execution, state: RequestState, error: Optional[str]) -> None:
        record = execution.record
        if not record.transition(state, error):
            return
        self.lifecycle.settle(record)
        with self._lock:
            key = (execution.client_id, execution.call.request_id)
            if self._by_client.get(key) is execution:
                del self._by_client[key]
        durations = record.durations()
        self.metrics.request_finished(record.tool_name, state.value, durations)
        if logger.isEnabledFor(logging.INFO):
            logger.info(json.dumps({
                "event": "request_finished",
                "request_id": record.request_id,
                "tool": record.tool_name,
                "state": state.value,
                "queue_ms": round((durations["queue_wait"] or 0) * 1000, 3),
                "run_ms": round((durations["execution"] or 0) * 1000, 3),
                "total_ms": round((durations["total"] or 0) * 1000, 3),
            }))
