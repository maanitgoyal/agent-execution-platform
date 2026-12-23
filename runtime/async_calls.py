"""Drive one tool call through the runtime from asyncio code without blocking the event loop."""

import asyncio
import concurrent.futures
from typing import Callable, Optional, Tuple

from runtime.engine import Execution, Outcome, Rejected, Runtime
from runtime.protocol import ToolCall
from runtime.scheduler import QueueCancelled, SchedulerClosed


def ignore_progress(done: int, total: Optional[int] = None) -> None:
    return None

def track(future: concurrent.futures.Future) -> asyncio.Future:
    wrapped = asyncio.wrap_future(future)
    wrapped.add_done_callback(consume_result)
    return wrapped

def consume_result(future: asyncio.Future) -> None:
    if not future.cancelled():
        future.exception()

def stop_waiter(execution: Execution) -> asyncio.Future:
    loop = asyncio.get_running_loop()
    stopped = loop.create_future()

    def wake() -> None:
        try:
            loop.call_soon_threadsafe(lambda: stopped.done() or stopped.set_result(True))
        except RuntimeError:
            pass

    execution.on_stop(wake)
    return stopped

async def wait_for_grant(runtime: Runtime, execution: Execution) -> Optional[Outcome]:
    try:
        await asyncio.wait_for(asyncio.shield(track(execution.entry.grant)), runtime.queue_budget(execution))
    except asyncio.TimeoutError:
        return runtime.queue_expired(execution)
    except (QueueCancelled, SchedulerClosed) as problem:
        return runtime.grant_failed(execution, problem)
    return None

async def wait_for_result(runtime: Runtime, execution: Execution) -> Outcome:
    finished = track(execution.future)
    stopped = stop_waiter(execution)
    await asyncio.wait({finished, stopped}, timeout=runtime.execution_budget(execution),
                       return_when=asyncio.FIRST_COMPLETED)
    if not stopped.done():
        stopped.cancel()
    return runtime.after_wait(execution)

async def run_call(
    runtime: Runtime,
    call: ToolCall,
    client_id: str,
    report_progress: Callable[[int, Optional[int]], None] = ignore_progress,
    on_admitted: Callable[[Execution], None] = lambda execution: None,
) -> Tuple[Optional[Execution], Outcome]:
    try:
        execution = runtime.admit(call, client_id)
    except Rejected as problem:
        return None, Outcome("rejected", message=str(problem))
    on_admitted(execution)
    try:
        outcome = await wait_for_grant(runtime, execution)
        if outcome is None:
            outcome = runtime.start(execution, report_progress, asyncio.get_running_loop())
        if outcome is None:
            outcome = await wait_for_result(runtime, execution)
    except asyncio.CancelledError:
        runtime.cancel(execution, "cancelled")
        if execution.future is None:
            settle_unstarted(runtime, execution)
        raise
    return execution, outcome

def settle_unstarted(runtime: Runtime, execution: Execution) -> None:
    if execution.entry.granted:
        runtime.start(execution, ignore_progress)
        return
    grant = execution.entry.grant
    if grant.done() and not grant.cancelled() and grant.exception() is not None:
        runtime.grant_failed(execution, grant.exception())
