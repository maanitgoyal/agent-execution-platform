"""Request lifecycle states, legal transitions and the manager that tracks them."""

import enum
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional


class RequestState(enum.Enum):
    RECEIVED = "RECEIVED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


TERMINAL_STATES = frozenset({
    RequestState.COMPLETED,
    RequestState.FAILED,
    RequestState.CANCELLED,
    RequestState.TIMED_OUT,
})

ALLOWED_TRANSITIONS = {
    RequestState.RECEIVED: frozenset({RequestState.QUEUED, RequestState.FAILED, RequestState.CANCELLED}),
    RequestState.QUEUED: frozenset({
        RequestState.RUNNING,
        RequestState.CANCELLED,
        RequestState.TIMED_OUT,
        RequestState.FAILED,
    }),
    RequestState.RUNNING: frozenset({
        RequestState.COMPLETED,
        RequestState.FAILED,
        RequestState.CANCELLED,
        RequestState.TIMED_OUT,
    }),
}


class RequestRecord:
    def __init__(self, client_id: str, tool_name: str, deadline: float) -> None:
        self.request_id = uuid.uuid4().hex
        self.client_id = client_id
        self.tool_name = tool_name
        self.deadline = deadline
        self.created_at = time.perf_counter()
        self.queued_at: Optional[float] = None
        self.started_at: Optional[float] = None
        self.completed_at: Optional[float] = None
        self.state = RequestState.RECEIVED
        self.error: Optional[str] = None
        self.stop_reason: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def cancel_requested(self) -> bool:
        return self.stop_reason is not None

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def transition(self, new_state: RequestState, error: Optional[str] = None) -> bool:
        with self._lock:
            if new_state not in ALLOWED_TRANSITIONS.get(self.state, ()):
                return False
            now = time.perf_counter()
            self.state = new_state
            if new_state is RequestState.QUEUED:
                self.queued_at = now
            elif new_state is RequestState.RUNNING:
                self.started_at = now
            else:
                self.completed_at = now
                self.error = error
            return True

    def request_stop(self, reason: str) -> bool:
        with self._lock:
            if self.state in TERMINAL_STATES or self.stop_reason is not None:
                return False
            self.stop_reason = reason
            return True

    def request_cancel(self) -> bool:
        return self.request_stop("cancelled")

    def durations(self) -> Dict[str, Optional[float]]:
        end = self.completed_at
        queue_wait = None
        if self.queued_at is not None:
            queue_end = self.started_at if self.started_at is not None else end
            queue_wait = None if queue_end is None else queue_end - self.queued_at
        execution = None
        if self.started_at is not None and end is not None:
            execution = end - self.started_at
        total = None if end is None else end - self.created_at
        return {"queue_wait": queue_wait, "execution": execution, "total": total}

    def describe(self) -> Dict[str, Any]:
        return {
            "job_id": self.request_id,
            "tool": self.tool_name,
            "state": self.state.value,
            "stopping": None if self.is_terminal else self.stop_reason,
            "error": self.error,
            "seconds": {name: None if value is None else round(value, 6) for name, value in self.durations().items()},
        }


class LifecycleManager:
    def __init__(self, history_limit: int = 1000) -> None:
        self._lock = threading.Lock()
        self._active: Dict[str, RequestRecord] = {}
        self._finished: "OrderedDict[str, RequestRecord]" = OrderedDict()
        self._history_limit = history_limit

    def create(self, client_id: str, tool_name: str, deadline: float) -> RequestRecord:
        record = RequestRecord(client_id, tool_name, deadline)
        with self._lock:
            self._active[record.request_id] = record
        return record

    def settle(self, record: RequestRecord) -> None:
        with self._lock:
            self._active.pop(record.request_id, None)
            self._finished[record.request_id] = record
            while len(self._finished) > self._history_limit:
                self._finished.popitem(last=False)

    def get(self, request_id: str) -> Optional[RequestRecord]:
        with self._lock:
            return self._active.get(request_id) or self._finished.get(request_id)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def describe(self, request_id: str) -> Optional[Dict[str, Any]]:
        record = self.get(request_id)
        return None if record is None else record.describe()

    def recent(self, limit: int) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._finished.values())[-limit:]
        return [record.describe() for record in records]
