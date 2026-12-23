"""Runtime-only concurrency benchmark. No model inference is involved.

Uses the existing load generator against the threaded and asyncio servers with a
fixed blocking I/O tool delay.

    python -B -m bench.runtime_clients
"""

import argparse
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.load import LoadSettings, run_load, summarise_run
from bench.run_comparison import free_port, start_server, stop_server

CLIENTS = (1, 10, 25, 50, 100)
SERVER_OPTIONS = [
    "--tool-set", "full",
    "--max-connections", "512",
    "--max-queue", "4096",
    "--max-concurrent", "128",
    "--max-per-client", "4",
    "--queue-timeout", "60",
    "--thread-workers", "128",
    "--process-workers", "2",
]


def process_sample(pid: int) -> Dict[str, float]:
    cpu = 0.0
    rss = 0.0
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)
        if handle:
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(ProcessMemoryCounters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                rss = float(counters.WorkingSetSize)
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if ctypes.windll.kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                                      ctypes.byref(kernel), ctypes.byref(user)):
                def ticks(value: wintypes.FILETIME) -> int:
                    return (value.dwHighDateTime << 32) + value.dwLowDateTime
                cpu = (ticks(kernel) + ticks(user)) / 10_000_000
            ctypes.windll.kernel32.CloseHandle(handle)
    return {"cpu_seconds": cpu, "rss_bytes": rss}

def sample_during(pid: int, stop: threading.Event, samples: List[Dict[str, float]]) -> None:
    while not stop.wait(0.2):
        samples.append(process_sample(pid))

def run_level(kind: str, clients: int, requests: int, latency_ms: int) -> Dict[str, Any]:
    from bench import run_comparison
    original = run_comparison.SERVER_OPTIONS
    run_comparison.SERVER_OPTIONS = SERVER_OPTIONS
    port = free_port()
    process = start_server(kind, port)
    samples: List[Dict[str, float]] = []
    stop = threading.Event()
    watcher = threading.Thread(target=sample_during, args=(process.pid, stop, samples), daemon=True)
    try:
        watcher.start()
        settings = LoadSettings(host="127.0.0.1", port=port, clients=clients, requests_per_client=requests,
                                mix={"io": 1.0}, io_latency_ms=latency_ms, seed=clients)
        started = time.perf_counter()
        result = __import__("asyncio").run(run_load(settings))
        wall = time.perf_counter() - started
        summary = summarise_run(result)
    finally:
        stop.set()
        watcher.join(timeout=2)
        stop_server(process)
        run_comparison.SERVER_OPTIONS = original
    rss = [sample["rss_bytes"] for sample in samples if sample["rss_bytes"]]
    cpu = [sample["cpu_seconds"] for sample in samples if sample["cpu_seconds"]]
    return {
        "server": kind,
        "clients": clients,
        "requests_per_client": requests,
        "io_latency_ms": latency_ms,
        "wall_seconds": round(wall, 3),
        "throughput_rps": summary["throughput_rps"],
        "latency_ms": summary["latency_ms"],
        "server_queue_ms": summary["server_queue_ms"],
        "server_run_ms": summary["server_run_ms"],
        "successful": summary["successful"],
        "failed": summary["failed"],
        "total": summary["total"],
        "error_rate": round(summary["failed"] / summary["total"], 4) if summary["total"] else 0.0,
        "cpu_seconds_max": round(max(cpu), 3) if cpu else None,
        "rss_bytes_max": int(max(rss)) if rss else None,
        "outcomes": summary["outcomes"],
    }

def markdown(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "| Server | Clients | req/s | p50 ms | p95 ms | p99 ms | queue p95 ms | run p95 ms | error rate | max RSS MiB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        rss = "-" if row["rss_bytes_max"] is None else round(row["rss_bytes_max"] / 2 ** 20, 1)
        lines.append("| {server} | {clients} | {throughput_rps} | {p50} | {p95} | {p99} | {queue} | {run} | {error_rate} | {rss} |".format(
            server=row["server"], clients=row["clients"], throughput_rps=row["throughput_rps"],
            p50=row["latency_ms"]["p50"], p95=row["latency_ms"]["p95"], p99=row["latency_ms"]["p99"],
            queue=row["server_queue_ms"]["p95"], run=row["server_run_ms"]["p95"],
            error_rate=row["error_rate"], rss=rss,
        ))
    return "\n".join(lines) + "\n"

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servers", default="threaded,async")
    parser.add_argument("--clients", default="1,10,25,50,100")
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--latency-ms", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "bench" / "results" / "runtime-clients")
    args = parser.parse_args(argv)
    rows = []
    for kind in args.servers.split(","):
        for clients in [int(part) for part in args.clients.split(",")]:
            row = run_level(kind, clients, args.requests, args.latency_ms)
            rows.append(row)
            print(f"{kind:8} clients={clients:3} rps={row['throughput_rps']:8} p95={row['latency_ms']['p95']} "
                  f"ok={row['successful']}/{row['total']}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workload": "query_database blocking I/O, no model inference",
        "server_options": SERVER_OPTIONS,
        "runs": rows,
    }
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "report.md").write_text(markdown(rows), encoding="utf-8")
    print(markdown(rows))
    return 0 if all(row["failed"] == 0 for row in rows) else 1

if __name__ == "__main__":
    sys.exit(main())
