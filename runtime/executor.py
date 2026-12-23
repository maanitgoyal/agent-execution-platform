"""Run tool handlers on a bounded thread pool, a process pool or an event loop."""

import asyncio
import concurrent.futures
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from runtime.process_pool import PoolClosed, ProcessWorkerPool
from runtime.registry import RuntimeView, ToolContext, ToolDef
from runtime.stop_flags import SharedStop, StopFlagPool


@dataclass
class ProcessContext:
    stop: SharedStop
    analysis_delay: float
    deadline: Optional[float] = None

    def report_progress(self, done: int, total: Optional[int] = None) -> None:
        return None

    def remaining(self) -> Optional[float]:
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())


def run_coroutine(handler: Callable[..., Any], arguments: Dict[str, Any], context: ToolContext) -> Any:
    return asyncio.run(handler(arguments, context))


class ToolExecutor:
    def __init__(self, thread_workers: int, process_workers: int, preload: Tuple[str, ...] = ()) -> None:
        self.thread_workers = thread_workers
        self.process_workers = process_workers
        self.preload = tuple(preload)
        self._thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=thread_workers, thread_name_prefix="tool-worker"
        )
        self._process_pool: Optional[ProcessWorkerPool] = None
        self._stop_flags: Optional[StopFlagPool] = None
        self._lock = threading.Lock()
        self._closed = False
        self._created_at = time.monotonic()
        self._thread_stats = {"active": 0, "completed": 0, "failed": 0, "busy_seconds": 0.0}
        self._async_stats = {"active": 0, "completed": 0, "failed": 0}

    def warm_up(self) -> None:
        pool = self._ensure_process_pool()
        self._ensure_stop_flags()
        warmers = [pool.submit(os.getpid) for _ in range(self.process_workers)]
        concurrent.futures.wait(warmers, timeout=60)

    def new_stop_signal(self, tool: ToolDef) -> Any:
        if tool.category == "cpu":
            return self._ensure_stop_flags().allocate()
        return threading.Event()

    def release_stop_signal(self, stop: Any) -> None:
        if isinstance(stop, SharedStop) and self._stop_flags is not None:
            self._stop_flags.release(stop)

    def make_context(
        self,
        tool: ToolDef,
        stop: Any,
        report_progress: Callable[[int, Optional[int]], None],
        deadline: Optional[float],
        analysis_delay: float,
        runtime_view: RuntimeView,
    ) -> Any:
        if tool.category == "cpu":
            return ProcessContext(stop=stop, analysis_delay=analysis_delay, deadline=deadline)
        return ToolContext(stop, report_progress, deadline, analysis_delay, runtime_view)

    def submit(
        self,
        tool: ToolDef,
        arguments: Dict[str, Any],
        context: Any,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> concurrent.futures.Future:
        if self._closed:
            raise RuntimeError("executor is shut down")
        if tool.category == "cpu":
            return self._ensure_process_pool().submit(tool.handler, arguments, context)
        if tool.category == "async_io" and loop is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(self._run_async(tool.handler, arguments, context), loop)
            return future
        if tool.category == "async_io":
            return self._thread_pool.submit(self._run_counted, run_coroutine, tool.handler, arguments, context)
        return self._thread_pool.submit(self._run_counted, tool.handler, arguments, context)

    def terminate(self, future: concurrent.futures.Future) -> bool:
        pool = self._process_pool
        return pool is not None and pool.terminate(future)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            threads = dict(self._thread_stats)
            async_tasks = dict(self._async_stats)
        capacity = max(self.thread_workers * (time.monotonic() - self._created_at), 1e-9)
        threads["utilization"] = round(min(threads.pop("busy_seconds") / capacity, 1.0), 4)
        threads["workers"] = self.thread_workers
        pool = self._process_pool
        processes = pool.snapshot() if pool is not None else {"workers": 0, "busy": 0}
        return {"threads": threads, "processes": processes, "async": async_tasks}

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            pool = self._process_pool
            stop_flags = self._stop_flags
        self._thread_pool.shutdown(wait=wait, cancel_futures=True)
        if pool is not None:
            pool.shutdown(wait=wait)
        if stop_flags is not None:
            stop_flags.close()

    def _run_counted(self, function: Callable[..., Any], *args: Any) -> Any:
        started = time.monotonic()
        self._update(self._thread_stats, "active", 1)
        succeeded = False
        try:
            value = function(*args)
            succeeded = True
            return value
        finally:
            with self._lock:
                self._thread_stats["active"] -= 1
                self._thread_stats["completed" if succeeded else "failed"] += 1
                self._thread_stats["busy_seconds"] += time.monotonic() - started

    async def _run_async(self, handler: Callable[..., Any], arguments: Dict[str, Any], context: ToolContext) -> Any:
        self._update(self._async_stats, "active", 1)
        succeeded = False
        try:
            value = await handler(arguments, context)
            succeeded = True
            return value
        finally:
            with self._lock:
                self._async_stats["active"] -= 1
                self._async_stats["completed" if succeeded else "failed"] += 1

    def _update(self, stats: Dict[str, Any], name: str, amount: int) -> None:
        with self._lock:
            stats[name] += amount

    def _ensure_process_pool(self) -> ProcessWorkerPool:
        with self._lock:
            if self._closed:
                raise PoolClosed("executor is shut down")
            if self._process_pool is None:
                self._process_pool = ProcessWorkerPool(self.process_workers, self.preload)
            return self._process_pool

    def _ensure_stop_flags(self) -> StopFlagPool:
        with self._lock:
            if self._closed:
                raise RuntimeError("executor is shut down")
            if self._stop_flags is None:
                self._stop_flags = StopFlagPool()
            return self._stop_flags
