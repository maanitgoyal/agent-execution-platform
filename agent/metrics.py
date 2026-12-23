"""Agent-level counters and latencies, published as the "agents" section of the runtime metrics."""

import threading
from collections import Counter, deque
from typing import Any, Deque, Dict

from runtime.metrics import summarise


class AgentMetrics:
    def __init__(self, sample_limit: int = 2000) -> None:
        self._lock = threading.Lock()
        self._counts: Counter = Counter()
        self._statuses: Counter = Counter()
        self._model_latency: Deque[float] = deque(maxlen=sample_limit)
        self._tool_latency: Deque[float] = deque(maxlen=sample_limit)
        self._task_duration: Deque[float] = deque(maxlen=sample_limit)
        self._tool_calls_per_task: Deque[float] = deque(maxlen=sample_limit)
        self._iterations: Deque[float] = deque(maxlen=sample_limit)

    def count(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[name] += amount

    def task_started(self) -> None:
        with self._lock:
            self._counts["tasks"] += 1
            self._counts["active"] += 1

    def task_finished(self, status: str, duration: float, tool_calls: int, iterations: int, tokens: int) -> None:
        with self._lock:
            self._counts["active"] -= 1
            self._statuses[status] += 1
            self._counts["tokens"] += tokens
            self._task_duration.append(duration)
            self._tool_calls_per_task.append(tool_calls)
            self._iterations.append(iterations)

    def model_request(self, latency: float, failed: bool) -> None:
        with self._lock:
            self._counts["model_requests"] += 1
            self._counts["model_errors"] += int(failed)
            self._model_latency.append(latency)

    def tool_call(self, latency: float, status: str) -> None:
        with self._lock:
            self._counts["tool_calls"] += 1
            self._counts["tool_" + status] += 1
            self._tool_latency.append(latency)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            counts = Counter(self._counts)
            statuses = Counter(self._statuses)
            model_latency = list(self._model_latency)
            tool_latency = list(self._tool_latency)
            durations = list(self._task_duration)
            per_task = list(self._tool_calls_per_task)
            iterations = list(self._iterations)
        return {
            "tasks": {
                "total": counts["tasks"],
                "active": counts["active"],
                "completed": statuses["completed"],
                "failed": statuses["failed"],
                "cancelled": statuses["cancelled"],
                "timed_out": statuses["timed_out"],
                "max_iterations": statuses["max_iterations"],
                "budget_exceeded": statuses["budget_exceeded"],
                "rejected": counts["tasks_rejected"],
            },
            "model_requests": {"total": counts["model_requests"], "errors": counts["model_errors"],
                               "retries": counts["model_retries"]},
            "tool_calls": {
                "total": counts["tool_calls"],
                "succeeded": counts["tool_success"],
                "failed": counts["tool_calls"] - counts["tool_success"],
                "retries": counts["tool_retries"],
                "unknown_tool": counts["unknown_tool"],
                "not_permitted": counts["not_permitted"],
                "invalid_arguments": counts["invalid_arguments"],
                "approval_denied": counts["approval_denied"],
                "dependency_errors": counts["dependency_errors"],
            },
            "tokens": counts["tokens"],
            "latency_seconds": {"model": summarise(model_latency), "tool": summarise(tool_latency),
                                "task": summarise(durations)},
            "tool_calls_per_task": summarise(per_task),
            "iterations_per_task": summarise(iterations),
        }
