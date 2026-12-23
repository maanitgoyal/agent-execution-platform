"""Portfolio tools that exercise each execution path of the runtime."""

import asyncio
import hashlib
import os
import platform
import random
import threading
from typing import Any, Dict, List, Optional

from runtime.registry import ToolCancelled, ToolContext, ToolDef, ToolRegistry


def schema(properties: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }

def integer(minimum: int, maximum: int) -> Dict[str, Any]:
    return {"type": "integer", "minimum": minimum, "maximum": maximum}

def pause(context: Any, seconds: float) -> None:
    if context.stop.wait(seconds):
        raise ToolCancelled("cancelled")

def check_stop(context: Any) -> None:
    if context.stop.is_set():
        raise ToolCancelled("cancelled")

async def fetch_remote_data(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    remaining = arguments["delay_ms"] / 1000
    while remaining > 0:
        if context.stop.is_set():
            raise ToolCancelled("cancelled")
        step = min(0.05, remaining)
        await asyncio.sleep(step)
        remaining -= step
    payload = hashlib.sha256(str(arguments["delay_ms"]).encode()).hexdigest()
    return {"source": "simulated", "delay_ms": arguments["delay_ms"], "payload": payload}

def query_database(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    pause(context, arguments.get("latency_ms", 20) / 1000)
    record_id = arguments["record_id"]
    rng = random.Random(record_id)
    return {"record_id": record_id, "name": f"record-{record_id}", "score": round(rng.uniform(0, 100), 2)}

def get_system_info(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    return {
        "system": platform.system(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "pid": os.getpid(),
    }

def calculate_primes(arguments: Dict[str, Any], context: Any) -> Dict[str, Any]:
    limit = arguments["limit"]
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    candidate = 2
    while candidate * candidate <= limit:
        if candidate % 64 == 0:
            check_stop(context)
        if sieve[candidate]:
            sieve[candidate * candidate::candidate] = bytearray(len(range(candidate * candidate, limit + 1, candidate)))
        candidate += 1
    return {"limit": limit, "prime_count": sum(sieve), "worker_pid": os.getpid()}

def matrix_multiply(arguments: Dict[str, Any], context: Any) -> Dict[str, Any]:
    size = arguments["size"]
    rng = random.Random(size)
    left = [[rng.random() for _ in range(size)] for _ in range(size)]
    right = [[rng.random() for _ in range(size)] for _ in range(size)]
    columns = list(zip(*right))
    trace = 0.0
    for row_index, row in enumerate(left):
        if row_index % 8 == 0:
            check_stop(context)
        trace += sum(a * b for a, b in zip(row, columns[row_index]))
    return {"size": size, "trace": round(trace, 6), "worker_pid": os.getpid()}

def hash_benchmark(arguments: Dict[str, Any], context: Any) -> Dict[str, Any]:
    digest = b"seed"
    for index in range(arguments["iterations"]):
        if index % 10000 == 0:
            check_stop(context)
        digest = hashlib.sha256(digest).digest()
    return {"iterations": arguments["iterations"], "digest": digest.hex(), "worker_pid": os.getpid()}

def analyse_dataset(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    batches = arguments["batches"]
    delay = arguments.get("batch_delay_ms", 50) / 1000
    rng = random.Random(batches)
    total = 0.0
    for batch in range(1, batches + 1):
        pause(context, delay)
        total += sum(rng.random() for _ in range(1000)) / 1000
        context.report_progress(batch, batches)
    return {"batches": batches, "mean_of_means": round(total / batches, 6)}

def process_file(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    stages = arguments["stages"]
    for stage in range(1, stages + 1):
        pause(context, arguments.get("stage_delay_ms", 100) / 1000)
        context.report_progress(stage, stages)
    return {"stages": stages, "status": "processed"}

def generate_report(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    sections = arguments["sections"]
    titles = []
    for section in range(1, sections + 1):
        pause(context, arguments.get("section_delay_ms", 100) / 1000)
        titles.append(f"Section {section}")
        context.report_progress(section, sections)
    return {"sections": titles}

def simulate_failure(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    pause(context, arguments.get("delay_ms", 0) / 1000)
    raise ValueError("simulated failure")

def simulate_timeout(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    pause(context, arguments["seconds"])
    return {"slept_seconds": arguments["seconds"]}

def exclusive_task(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    pause(context, arguments.get("hold_ms", 200) / 1000)
    return {"held_ms": arguments.get("hold_ms", 200)}

def simulate_slow_consumer(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    events = arguments["events"]
    interval = arguments.get("interval_ms", 10) / 1000
    for event in range(1, events + 1):
        pause(context, interval)
        context.report_progress(event, events)
    return {"events": events}

def get_job_status(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    status = context.runtime_view.job_status(arguments["job_id"])
    return status or {"job_id": arguments["job_id"], "state": "UNKNOWN"}

def get_server_metrics(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    return context.runtime_view.metrics_snapshot()

def make_counter() -> Any:
    lock = threading.Lock()
    state = {"value": 0}

    def increment_counter(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
        with lock:
            state["value"] += arguments.get("amount", 1)
            return {"value": state["value"]}

    return increment_counter

def register(registry: ToolRegistry) -> None:
    tools = [
        ToolDef("fetch_remote_data", "Simulate a non-blocking remote fetch on the event loop.",
                schema({"delay_ms": integer(0, 5000)}, ["delay_ms"]),
                "async_io", fetch_remote_data, timeout=10.0, max_concurrent=64),
        ToolDef("query_database", "Simulate a blocking database lookup.",
                schema({"record_id": integer(1, 100000), "latency_ms": integer(0, 5000)}, ["record_id"]),
                "blocking_io", query_database, timeout=10.0, max_concurrent=64),
        ToolDef("get_system_info", "Return basic information about the server process.",
                schema({}), "blocking_io", get_system_info, timeout=5.0, max_concurrent=16),
        ToolDef("calculate_primes", "Count primes up to a limit in a worker process.",
                schema({"limit": integer(2, 5000000)}, ["limit"]),
                "cpu", calculate_primes, timeout=30.0, max_concurrent=4),
        ToolDef("matrix_multiply", "Multiply two square matrices in a worker process and return the trace.",
                schema({"size": integer(1, 200)}, ["size"]),
                "cpu", matrix_multiply, timeout=30.0, max_concurrent=4),
        ToolDef("hash_benchmark", "Run repeated SHA-256 hashing in a worker process.",
                schema({"iterations": integer(1, 5000000)}, ["iterations"]),
                "cpu", hash_benchmark, timeout=30.0, max_concurrent=4),
        ToolDef("analyse_dataset", "Analyse synthetic data in batches with progress.",
                schema({"batches": integer(1, 200), "batch_delay_ms": integer(0, 2000)}, ["batches"]),
                "blocking_io", analyse_dataset, timeout=120.0, max_concurrent=32, supports_streaming=True),
        ToolDef("process_file", "Simulate a multi-stage file pipeline with progress.",
                schema({"stages": integer(1, 50), "stage_delay_ms": integer(0, 2000)}, ["stages"]),
                "blocking_io", process_file, timeout=120.0, max_concurrent=32, supports_streaming=True),
        ToolDef("generate_report", "Build a report section by section with progress.",
                schema({"sections": integer(1, 50), "section_delay_ms": integer(0, 2000)}, ["sections"]),
                "blocking_io", generate_report, timeout=120.0, max_concurrent=32, supports_streaming=True),
        ToolDef("simulate_failure", "Always fail after an optional delay.",
                schema({"delay_ms": integer(0, 5000)}), "blocking_io", simulate_failure, timeout=10.0, max_concurrent=64),
        ToolDef("simulate_timeout", "Sleep for the requested seconds. The execution limit is 2 seconds.",
                schema({"seconds": {"type": "number", "minimum": 0, "maximum": 60}}, ["seconds"]),
                "blocking_io", simulate_timeout, timeout=2.0, max_concurrent=64),
        ToolDef("exclusive_task", "Hold a single exclusive slot. Waits longer than 250 ms in the queue time out.",
                schema({"hold_ms": integer(0, 10000)}), "blocking_io", exclusive_task,
                timeout=15.0, max_concurrent=1, queue_timeout=0.25),
        ToolDef("simulate_slow_consumer", "Emit many progress events at a fixed interval.",
                schema({"events": integer(1, 5000), "interval_ms": integer(0, 2000)}, ["events"]),
                "blocking_io", simulate_slow_consumer, timeout=300.0, max_concurrent=64, supports_streaming=True),
        ToolDef("increment_counter", "Increment a shared counter safely and return the new value.",
                schema({"amount": integer(1, 1000)}), "blocking_io", make_counter(), timeout=5.0, max_concurrent=64,
                read_only=False, idempotent=False),
        ToolDef("get_job_status", "Look up the lifecycle state of a recent request by its job id.",
                schema({"job_id": {"type": "string"}}, ["job_id"]),
                "blocking_io", get_job_status, timeout=5.0, max_concurrent=16),
        ToolDef("get_server_metrics", "Return runtime metrics. Never includes keys or arguments.",
                schema({}), "blocking_io", get_server_metrics, timeout=5.0, max_concurrent=16),
    ]
    for tool in tools:
        registry.register(tool)
