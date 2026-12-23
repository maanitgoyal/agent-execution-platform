"""Long-lived worker processes where one worker can be stopped without breaking the others."""

import concurrent.futures
import importlib
import multiprocessing
import multiprocessing.connection
import os
import signal
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


class WorkerLost(Exception):
    pass


class WorkerTerminated(WorkerLost):
    pass


class PoolClosed(RuntimeError):
    pass


def exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        multiprocessing.connection.wait([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()

def ignore_group_stop_signals() -> None:
    # Ctrl+C and Ctrl+Break reach the whole process group, but only the pool may stop a worker.
    for name in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)

def worker_main(jobs: Any, results: Any, preload: Tuple[str, ...] = ()) -> None:
    ignore_group_stop_signals()
    exit_with_parent()
    for module in preload:
        try:
            importlib.import_module(module)
        except Exception:
            pass
    while True:
        try:
            job = jobs.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        function, args = job
        try:
            reply = (True, function(*args))
        except BaseException as problem:
            reply = (False, problem)
        try:
            results.send(reply)
        except Exception as problem:
            results.send((False, RuntimeError(f"result could not be returned: {type(problem).__name__}")))


class Worker:
    def __init__(self, context: Any, preload: Tuple[str, ...]) -> None:
        job_reader, self.jobs = context.Pipe(duplex=False)
        self.results, result_writer = context.Pipe(duplex=False)
        self.process = context.Process(target=worker_main, args=(job_reader, result_writer, preload), daemon=True)
        self.process.start()
        job_reader.close()
        result_writer.close()
        self.future: Optional[concurrent.futures.Future] = None
        self.started_at = 0.0
        self.terminating = False
        self.collector: Optional[threading.Thread] = None

    def close(self) -> None:
        for connection in (self.jobs, self.results):
            try:
                connection.close()
            except OSError:
                pass


class ProcessWorkerPool:
    def __init__(self, size: int, preload: Tuple[str, ...] = ()) -> None:
        self._context = multiprocessing.get_context("spawn")
        self._size = size
        self._preload = tuple(preload)
        self._lock = threading.Lock()
        self._workers: List[Worker] = []
        self._idle: Deque[Worker] = deque()
        self._pending: Deque[Tuple[concurrent.futures.Future, Callable[..., Any], tuple]] = deque()
        self._closed = False
        self._created_at = time.monotonic()
        self._busy_seconds = 0.0
        self._counts = {"completed": 0, "failed": 0, "terminated": 0, "replaced": 0}
        for _ in range(size):
            self._add_worker()

    def submit(self, function: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._closed:
                raise PoolClosed("process pool is shut down")
            self._pending.append((future, function, args))
        self._dispatch()
        return future

    def terminate(self, future: concurrent.futures.Future) -> bool:
        with self._lock:
            worker = next((item for item in self._workers if item.future is future), None)
            if worker is None or worker.terminating:
                return False
            worker.terminating = True
            self._counts["terminated"] += 1
        worker.process.kill()
        return True

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            busy = [worker for worker in self._workers if worker.future is not None]
            busy_seconds = self._busy_seconds + sum(now - worker.started_at for worker in busy)
            capacity = max(self._size * (now - self._created_at), 1e-9)
            return {
                "workers": len(self._workers),
                "busy": len(busy),
                "pending": len(self._pending),
                **self._counts,
                "utilization": round(min(busy_seconds / capacity, 1.0), 4),
            }

    def shutdown(self, wait: bool = True, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending)
            self._pending.clear()
            workers = list(self._workers)
        for future, _function, _args in pending:
            future.cancel()
        for worker in workers:
            if worker.future is None or wait:
                try:
                    worker.jobs.send(None)
                except (OSError, ValueError):
                    pass
        deadline = time.monotonic() + (timeout if wait else 0.0)
        for worker in workers:
            worker.process.join(max(0.0, deadline - time.monotonic()))
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(2)
        for worker in workers:
            if worker.collector is not None:
                worker.collector.join(5)

    def _add_worker(self) -> None:
        worker = Worker(self._context, self._preload)
        with self._lock:
            closed = self._closed
            if not closed:
                self._workers.append(worker)
                self._idle.append(worker)
        if closed:
            worker.process.kill()
            worker.process.join(2)
            worker.close()
            return
        worker.collector = threading.Thread(target=self._collect, args=(worker,), daemon=True, name="process-collector")
        worker.collector.start()

    def _dispatch(self) -> None:
        while True:
            with self._lock:
                if not self._idle or not self._pending:
                    return
                future, function, args = self._pending.popleft()
                if not future.set_running_or_notify_cancel():
                    continue
                worker = self._idle.popleft()
                worker.future = future
                worker.started_at = time.monotonic()
            try:
                worker.jobs.send((function, args))
            except (OSError, ValueError, EOFError):
                worker.process.kill()
            except Exception as problem:
                self._finish(worker, False, problem)

    def _collect(self, worker: Worker) -> None:
        while True:
            multiprocessing.connection.wait([worker.results, worker.process.sentinel])
            try:
                if not worker.results.poll():
                    self._lose(worker)
                    return
                success, value = worker.results.recv()
            except (EOFError, OSError):
                self._lose(worker)
                return
            except Exception as problem:
                success, value = False, RuntimeError(f"result could not be read: {type(problem).__name__}")
            self._finish(worker, success, value)

    def _finish(self, worker: Worker, success: bool, value: Any) -> None:
        with self._lock:
            future = worker.future
            worker.future = None
            self._busy_seconds += time.monotonic() - worker.started_at
            self._counts["completed" if success else "failed"] += 1
            if not worker.terminating:
                self._idle.append(worker)
        if future is not None:
            resolve(future, success, value)
        self._dispatch()

    def _lose(self, worker: Worker) -> None:
        with self._lock:
            future = worker.future
            worker.future = None
            if future is not None:
                self._busy_seconds += time.monotonic() - worker.started_at
                self._counts["failed"] += 1
            self._workers.remove(worker)
            if worker in self._idle:
                self._idle.remove(worker)
            replace = not self._closed
            if replace:
                self._counts["replaced"] += 1
        worker.process.join(2)
        worker.close()
        if future is not None:
            problem = WorkerTerminated("worker process was terminated") if worker.terminating else WorkerLost("worker process exited unexpectedly")
            resolve(future, False, problem)
        if replace:
            self._add_worker()
            self._dispatch()

def resolve(future: concurrent.futures.Future, success: bool, value: Any) -> None:
    try:
        if success:
            future.set_result(value)
        else:
            future.set_exception(value)
    except concurrent.futures.InvalidStateError:
        pass
