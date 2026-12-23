"""Bounded admission control shared by the threaded and asyncio servers."""

import concurrent.futures
import hashlib
import itertools
import threading
import time
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional

POLICIES = ("fifo", "round_robin")


class QueueFull(Exception):
    pass


class SchedulerClosed(Exception):
    pass


class QueueCancelled(Exception):
    pass


class SchedulerEntry:
    def __init__(self, request_id: str, client_id: str, tool_name: str, tool_limit: int,
                 pool: Optional[str], sequence: int) -> None:
        self.request_id = request_id
        self.client_id = client_id
        self.tool_name = tool_name
        self.tool_limit = tool_limit
        self.pool = pool
        self.sequence = sequence
        self.grant: concurrent.futures.Future = concurrent.futures.Future()
        self.enqueued_at = time.monotonic()
        self.granted = False
        self.released = False


def anonymise(client_id: str) -> str:
    return hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:10]

def settle_future(future: concurrent.futures.Future, reason: BaseException) -> None:
    try:
        future.set_exception(reason)
    except concurrent.futures.InvalidStateError:
        pass


class Scheduler:
    def __init__(self, max_concurrent: int, max_queue: int, max_per_client: int, policy: str = "fifo",
                 pool_limits: Optional[Dict[str, int]] = None) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown scheduling policy: {policy}")
        if max_concurrent < 1 or max_per_client < 1 or max_queue < 0:
            raise ValueError("scheduler limits must be positive")
        self.max_concurrent = max_concurrent
        self.max_queue = max_queue
        self.max_per_client = max_per_client
        self.policy = policy
        self.pool_limits = dict(pool_limits or {})
        self._lock = threading.Lock()
        self._waiting: List[SchedulerEntry] = []
        self._client_turns: Deque[str] = deque()
        self._running_total = 0
        self._running_by_client: Counter = Counter()
        self._running_by_tool: Counter = Counter()
        self._running_by_pool: Counter = Counter()
        self._sequence = itertools.count()
        self._closed = False
        self._peak_waiting = 0
        self._peak_running = 0
        self._granted_total = 0
        self._rejected_total = 0

    def submit(self, request_id: str, client_id: str, tool_name: str, tool_limit: int,
               pool: Optional[str] = None) -> SchedulerEntry:
        with self._lock:
            if self._closed:
                raise SchedulerClosed("server is shutting down")
            entry = SchedulerEntry(request_id, client_id, tool_name, tool_limit, pool, next(self._sequence))
            self._waiting.append(entry)
            if client_id not in self._client_turns:
                self._client_turns.append(client_id)
            ready = self._dispatch()
            overflow = not entry.granted and len(self._waiting) > self.max_queue
            if overflow:
                self._remove_waiting(entry)
                self._rejected_total += 1
            self._peak_waiting = max(self._peak_waiting, len(self._waiting))
        self._grant(ready)
        if overflow:
            raise QueueFull("execution queue is full")
        return entry

    def release(self, entry: SchedulerEntry) -> None:
        with self._lock:
            if not entry.granted or entry.released:
                return
            entry.released = True
            self._running_total -= 1
            self._running_by_client[entry.client_id] -= 1
            self._running_by_tool[entry.tool_name] -= 1
            if entry.pool is not None:
                self._running_by_pool[entry.pool] -= 1
            ready = self._dispatch()
        self._grant(ready)

    def withdraw(self, entry: SchedulerEntry, reason: Optional[BaseException]) -> bool:
        with self._lock:
            if entry.granted or entry not in self._waiting:
                return False
            self._remove_waiting(entry)
        if reason is None:
            entry.grant.cancel()
        else:
            settle_future(entry.grant, reason)
        return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            waiting = list(self._waiting)
            self._waiting.clear()
            self._client_turns.clear()
        for entry in waiting:
            settle_future(entry.grant, SchedulerClosed("server is shutting down"))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "policy": self.policy,
                "waiting": len(self._waiting),
                "peak_waiting": self._peak_waiting,
                "running": self._running_total,
                "peak_running": self._peak_running,
                "granted_total": self._granted_total,
                "rejected_queue_full": self._rejected_total,
                "running_by_tool": {name: count for name, count in self._running_by_tool.items() if count > 0},
                "running_by_pool": {name: count for name, count in self._running_by_pool.items() if count > 0},
                "running_by_client": {
                    anonymise(client): count for client, count in self._running_by_client.items() if count > 0
                },
                "limits": {
                    "max_concurrent": self.max_concurrent,
                    "max_queue": self.max_queue,
                    "max_per_client": self.max_per_client,
                    "pools": dict(self.pool_limits),
                },
                "closed": self._closed,
            }

    def invariant_problems(self) -> List[str]:
        with self._lock:
            problems = []
            counters = [self._running_by_client, self._running_by_tool, self._running_by_pool]
            if not 0 <= self._running_total <= self.max_concurrent:
                problems.append(f"running total {self._running_total} outside 0..{self.max_concurrent}")
            if any(value < 0 for counter in counters for value in counter.values()):
                problems.append("a running counter is negative")
            if any(value > self.max_per_client for value in self._running_by_client.values()):
                problems.append("per-client limit exceeded")
            for pool, count in self._running_by_pool.items():
                if count > self.pool_limits.get(pool, count):
                    problems.append(f"pool {pool} limit exceeded")
            if sum(self._running_by_client.values()) != self._running_total:
                problems.append("client counters do not add up")
            if sum(self._running_by_tool.values()) != self._running_total:
                problems.append("tool counters do not add up")
            if len(self._waiting) > self.max_queue:
                problems.append("queue is over its limit")
            return problems

    def _dispatch(self) -> List[SchedulerEntry]:
        ready = []
        while self._running_total < self.max_concurrent:
            entry = self._next_eligible()
            if entry is None:
                break
            self._remove_waiting(entry)
            entry.granted = True
            self._running_total += 1
            self._running_by_client[entry.client_id] += 1
            self._running_by_tool[entry.tool_name] += 1
            if entry.pool is not None:
                self._running_by_pool[entry.pool] += 1
            self._granted_total += 1
            self._peak_running = max(self._peak_running, self._running_total)
            ready.append(entry)
        return ready

    def _next_eligible(self) -> Optional[SchedulerEntry]:
        if self.policy == "fifo":
            return next((entry for entry in self._waiting if self._fits(entry)), None)
        for _ in range(len(self._client_turns)):
            client_id = self._client_turns[0]
            self._client_turns.rotate(-1)
            for entry in self._waiting:
                if entry.client_id == client_id and self._fits(entry):
                    return entry
        return None

    def _fits(self, entry: SchedulerEntry) -> bool:
        if entry.pool is not None and entry.pool in self.pool_limits:
            if self._running_by_pool[entry.pool] >= self.pool_limits[entry.pool]:
                return False
        return (
            self._running_by_client[entry.client_id] < self.max_per_client
            and self._running_by_tool[entry.tool_name] < entry.tool_limit
        )

    def _remove_waiting(self, entry: SchedulerEntry) -> None:
        self._waiting.remove(entry)
        if not any(other.client_id == entry.client_id for other in self._waiting):
            try:
                self._client_turns.remove(entry.client_id)
            except ValueError:
                pass

    def _grant(self, ready: List[SchedulerEntry]) -> None:
        for entry in ready:
            try:
                entry.grant.set_result(True)
            except concurrent.futures.InvalidStateError:
                self.release(entry)
