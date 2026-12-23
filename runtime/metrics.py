"""Thread-safe counters, gauges and latency samples for one runtime."""

import threading
import time
from collections import Counter, defaultdict, deque
from typing import Any, Deque, Dict, Iterable, Optional

STATE_COUNTERS = {
    "COMPLETED": "completed",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "TIMED_OUT": "timed_out",
}


def percentile(ordered: list, ratio: float) -> float:
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round(ratio * (len(ordered) - 1))))
    return ordered[index]

def summarise(samples: Iterable[float]) -> Dict[str, float]:
    ordered = sorted(samples)
    if not ordered:
        return {"count": 0, "average": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(ordered),
        "average": round(sum(ordered) / len(ordered), 6),
        "p50": round(percentile(ordered, 0.50), 6),
        "p95": round(percentile(ordered, 0.95), 6),
        "p99": round(percentile(ordered, 0.99), 6),
        "max": round(ordered[-1], 6),
    }


class Metrics:
    def __init__(self, sample_limit: int = 10000, tool_sample_limit: int = 2000) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._requests: Counter = Counter()
        self._tools: Dict[str, Counter] = defaultdict(Counter)
        self._tool_execution: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=tool_sample_limit))
        self._gauges: Counter = Counter()
        self._streams: Counter = Counter()
        self._stream_buffer_peak = 0
        self._queue_wait: Deque[float] = deque(maxlen=sample_limit)
        self._execution_time: Deque[float] = deque(maxlen=sample_limit)
        self._total_time: Deque[float] = deque(maxlen=sample_limit)

    def http_request(self) -> None:
        self._count(self._requests, "http_requests")

    def request_received(self, tool_name: str) -> None:
        with self._lock:
            self._requests["received"] += 1
            self._tools[tool_name]["total"] += 1

    def request_rejected(self, tool_name: str) -> None:
        with self._lock:
            self._requests["rejected"] += 1
            self._tools[tool_name]["rejected"] += 1

    def connection_rejected(self) -> None:
        self._count(self._requests, "connections_rejected")

    def request_finished(self, tool_name: str, state: str, durations: Dict[str, Optional[float]]) -> None:
        outcome = STATE_COUNTERS[state]
        with self._lock:
            self._requests[outcome] += 1
            self._tools[tool_name][outcome] += 1
            if durations["queue_wait"] is not None:
                self._queue_wait.append(durations["queue_wait"])
            if durations["execution"] is not None:
                self._execution_time.append(durations["execution"])
                self._tool_execution[tool_name].append(durations["execution"])
            if durations["total"] is not None:
                self._total_time.append(durations["total"])

    def connection_opened(self) -> None:
        self._count(self._gauges, "connections")

    def connection_closed(self) -> None:
        self._count(self._gauges, "connections", -1)

    def execution_started(self) -> None:
        self._count(self._gauges, "executions")

    def execution_finished(self) -> None:
        self._count(self._gauges, "executions", -1)

    def worker_terminated(self) -> None:
        self._count(self._requests, "workers_terminated")

    def stream_started(self) -> None:
        self._count(self._streams, "total")

    def stream_finished(self, result: str, coalesced: int, buffer_peak: int) -> None:
        with self._lock:
            self._streams[result] += 1
            self._streams["progress_coalesced"] += coalesced
            self._stream_buffer_peak = max(self._stream_buffer_peak, buffer_peak)

    def progress_sent(self, count: int) -> None:
        self._count(self._streams, "progress_events", count)

    def gauge(self, name: str) -> int:
        with self._lock:
            return self._gauges[name]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            requests = Counter(self._requests)
            gauges = Counter(self._gauges)
            streams = Counter(self._streams)
            buffer_peak = self._stream_buffer_peak
            tools = {name: Counter(counts) for name, counts in self._tools.items()}
            tool_execution = {name: list(samples) for name, samples in self._tool_execution.items()}
            queue_wait = list(self._queue_wait)
            execution_time = list(self._execution_time)
            total_time = list(self._total_time)
        uptime = max(time.monotonic() - self._started_at, 1e-9)
        finished = sum(requests[name] for name in STATE_COUNTERS.values())
        return {
            "uptime_seconds": round(uptime, 3),
            "requests": {
                "total": requests["received"],
                "completed": requests["completed"],
                "failed": requests["failed"],
                "cancelled": requests["cancelled"],
                "timed_out": requests["timed_out"],
                "rejected": requests["rejected"],
                "connections_rejected": requests["connections_rejected"],
                "http_requests": requests["http_requests"],
                "workers_terminated": requests["workers_terminated"],
            },
            "tools": {
                name: {
                    "total": counts["total"],
                    "completed": counts["completed"],
                    "failed": counts["failed"],
                    "cancelled": counts["cancelled"],
                    "timed_out": counts["timed_out"],
                    "rejected": counts["rejected"],
                    "execution_seconds": summarise(tool_execution.get(name, [])),
                }
                for name, counts in tools.items()
            },
            "active": {"connections": gauges["connections"], "executions": gauges["executions"]},
            "streams": {
                "total": streams["total"],
                "completed": streams["completed"],
                "failed": streams["failed"],
                "cancelled": streams["cancelled"],
                "progress_events": streams["progress_events"],
                "progress_coalesced": streams["progress_coalesced"],
                "buffer_peak": buffer_peak,
            },
            "latency_seconds": {
                "queue_wait": summarise(queue_wait),
                "execution": summarise(execution_time),
                "total": summarise(total_time),
            },
            "finished_per_second": round(finished / uptime, 3),
        }

    def _count(self, counter: Counter, name: str, amount: int = 1) -> None:
        with self._lock:
            counter[name] += amount
