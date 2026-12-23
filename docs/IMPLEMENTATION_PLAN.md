# Design notes

These notes explain the main design choices. The README covers how to use the runtime and lists what is and is not implemented.

## One runtime, two servers

`runtime/engine.py` holds everything that decides what happens to a tool call: admission, the scheduler, the executor, lifecycle records, time limits, cancellation, shutdown and metrics. The two servers only deal with sockets. The threaded server blocks on futures and the asyncio server awaits them. That way both servers follow the same rules and the tests can check them in the same way.

## Scheduler grants are futures

Each queued call gets a `concurrent.futures.Future` that the scheduler completes when a slot is free. A blocking thread can wait on it with `result(timeout)`, and the asyncio server can wrap it with `asyncio.wrap_future`. Grants are completed outside the scheduler lock, so a waiter can never deadlock against the scheduler.

The scheduler also knows which execution pool a call needs. CPU calls are capped at the number of worker processes (`pool_limits={"cpu": process_workers}`), so an admitted CPU call always has a free worker. Before this, three CPU tools with a limit of 4 each could admit 12 calls onto 4 processes, and the extra 8 waited inside the pool while counting as running.

## A stop is a request, not a final state

When a call is cancelled, times out, loses its client or meets a shutdown, the runtime records a stop reason and signals the tool. It does not move the call to a final state yet. The final state is written only when the worker's future finishes, in `Runtime.settle_worker`. The stop reason decides that state: `timed_out` gives TIMED_OUT and every other reason gives CANCELLED. Until then the call keeps its scheduler slot, its stop flag and its place in the running count.

The client does not have to wait for that. A timed-out or cancelled call gets its reply as soon as the stop is requested, and `get_job_status` shows the call as RUNNING with a `stopping` reason until the work really ends.

## Hard termination for CPU work only

Threads cannot be killed safely in Python, so blocking and async tools are only ever stopped cooperatively. CPU tools run in `runtime/process_pool.py`, a small pool where each worker is its own process with its own pipes. That makes it possible to kill exactly one worker. When a CPU call is asked to stop, the runtime sets its shared-memory stop flag and starts a timer (`--cancel-grace`, 2 seconds by default). If the call is still running when the timer fires, only that worker process is killed, its future fails with `WorkerTerminated`, and a fresh worker takes its place. Other calls in the pool are not affected.

`concurrent.futures.ProcessPoolExecutor` was replaced because it has no way to stop one task, and losing one of its workers breaks the whole pool.

Each worker's result reader waits on both the result pipe and the process sentinel. On Windows, a child that is killed before it has finished starting never takes ownership of its pipe handles, so waiting on the pipe alone would never see the end of the stream.

Workers import the modules of every registered CPU tool when they start, including replacement workers. Before this, the first job on a fresh worker spent its first moments importing the tool module while unpickling the job. On a slow file system that took longer than the cancel grace period, so a well-behaved tool could be killed before it ever checked its stop flag.

A kill request marks the worker as terminating under the pool lock, so a second request for the same job returns `False` and is not counted twice. The pool removes a lost worker and decides whether to replace it under the same lock that `shutdown` uses to close the pool. A replacement that finishes starting after the pool has closed is killed straight away instead of being added. `shutdown` waits for each worker's result reader to finish, so the pool's counters are final when it returns.

Workers ignore SIGINT and SIGBREAK. Ctrl+C in a terminal and Ctrl+Break on Windows go to every process in the group, and that includes the workers. Before this change they died the moment the server started its graceful shutdown, so a CPU call that was still running failed with "worker process exited unexpectedly" instead of getting the shutdown grace period. Now a worker only stops when the pool tells it to, when the pool kills it, or when its parent dies.

## Who owns the stop flag memory

The parent's `StopFlagPool` creates the shared-memory block, is the only code that unlinks it, and unlinks it once in `close`. Workers only attach. On Python 3.13 and newer they attach with `track=False`. On older versions a spawned worker on Linux shares the parent's resource tracker, which keeps one set of names. Attaching adds a name that is already there, which changes nothing.

The first version called `resource_tracker.unregister` in the worker after attaching. Because the tracker is shared, that removed the parent's own registration. The parent's later unlink then failed inside the tracker with `KeyError: '/psm_...'`. If the server had been killed in between, the segment would also have been left in `/dev/shm`, because nothing was tracking it any more. On Windows the block is freed when the last handle closes, so there is no tracker involved.

## Signals in the asyncio server

The asyncio server used to raise `KeyboardInterrupt` from its SIGTERM handler. Linux runs signal handlers on the main thread, which is the thread running the event loop, so the exception could arrive in the middle of `asyncio.run`'s own task cleanup. The server then waited forever and never reached the runtime shutdown. The handler now calls `loop.call_soon_threadsafe` to set an event, and `main()` awaits that event before running the shutdown as ordinary code. The threaded server keeps the `KeyboardInterrupt` approach because its main thread is just blocked in `serve_forever`.

## First final state wins

`RequestRecord.transition` only allows legal moves and only one final state. Settlement is also claimed once per call, so a cancel racing a completion either finds the future already done (completion wins) or records a stop reason first (the call ends as CANCELLED). Metrics are recorded only by the winning transition, so nothing is counted twice.

## Three deadlines

- The queue timeout limits how long a call may wait for a slot. A tool can set a shorter one, like `exclusive_task`.
- The execution timeout limits run time. It is the smaller of the server limit and the tool's own limit.
- The overall deadline (`--request-timeout`) is measured from arrival.

The queue wait is capped by the overall deadline. `Runtime.start` refuses to start a call whose overall deadline has already passed. The deadline a tool sees in `context.deadline` and `context.remaining()` is the earlier of its execution limit and the overall deadline, and CPU tools get the same value in their process context.

## Stop flags for worker processes

The first version used a `multiprocessing.Manager` event per call. Every call then paid for a manager round trip and a new pipe connection from the worker, which made one CPU call cost about 50 to 70 ms when the work itself took about 10 ms. The current version gives each call one byte in a shared-memory block (`runtime/stop_flags.py`). Setting and checking a flag is a plain memory access.

Workers start a thread that waits on the parent process sentinel and exits if the server dies. Without it, killing the server on Windows left the worker processes running.

## Disconnect detection in the threaded server

The first version started one watcher thread per request, and each one polled `select` every 50 ms. That stopped the threaded server from scaling past about 500 requests per second in the blocking I/O benchmark. Now one monitor thread per server waits on a selector with a wake-up socket pair. Calls are added when they start and removed when they finish, with no polling.

## Progress streaming

`ProgressChannel` sits between a tool and the connection that streams its progress. Publishing never blocks the tool. When the buffer is full, the newest update replaces the last one in the buffer, so progress values only increase and memory stays bounded. The connection drains whatever is buffered, sends it as one chunk, and sends the final result last. A stream that is cancelled or timed out stops sending progress and ends with a final error event and the chunked terminator. A stream whose client has gone just closes.

## Shutdown

1. Stop accepting connections.
2. Close the scheduler. Queued calls get HTTP 503 and end as CANCELLED.
3. Give running calls `--shutdown-grace` seconds to finish.
4. Ask the rest to stop with reason `shutdown`. They reply "server is shutting down" and stuck CPU workers are killed after `--cancel-grace`.
5. Shut the executors down.

If a blocking thread still ignores its stop signal after all that, the server logs how many are stuck and exits with `os._exit` instead of hanging on the thread at interpreter exit.
