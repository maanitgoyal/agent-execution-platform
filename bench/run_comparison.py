"""Run benchmark scenarios A to F against the threaded and asyncio servers."""

import argparse
import asyncio
import csv
import json
import os
import platform
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.load import LoadSettings, run_load, summarise_run

ENTRY_POINTS = {"threaded": "server.py", "async": "server_async.py"}
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "A": {"title": "sequential baseline", "requests_per_client": 40, "mix": {"io": 1.0}, "fixed_clients": 1},
    "B": {"title": "blocking I/O", "requests_per_client": 6, "mix": {"io": 1.0}},
    "C": {"title": "CPU in process pool", "requests_per_client": 3, "mix": {"cpu": 1.0}},
    "D": {"title": "streaming with slow readers", "requests_per_client": 2, "mix": {"stream": 1.0}, "slow_read_ms": 5},
    "E": {"title": "mixed 70/20/10", "requests_per_client": 5, "mix": {"io": 0.7, "cpu": 0.2, "stream": 0.1}},
    "F": {"title": "failures, timeouts and cancels", "requests_per_client": 4,
          "mix": {"io": 0.4, "fail": 0.15, "timeout": 0.1, "queue_timeout": 0.15, "explicit_cancel": 0.1,
                  "disconnect": 0.1}},
}
SERVER_OPTIONS = [
    "--tool-set", "full",
    "--max-connections", "512",
    "--max-queue", "4096",
    "--max-concurrent", "64",
    "--max-per-client", "4",
    "--queue-timeout", "60",
    "--process-workers", "4",
]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

def start_server(kind: str, port: int) -> subprocess.Popen:
    command = [sys.executable, "-B", ENTRY_POINTS[kind], "--port", str(port), *SERVER_OPTIONS]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=flags)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return process
        except OSError:
            time.sleep(0.1)
    process.kill()
    raise RuntimeError(f"{kind} server did not start")

def stop_server(process: subprocess.Popen) -> None:
    if os.name == "nt":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()

def settings_for(scenario: Dict[str, Any], port: int, clients: int, seed: int, requests: int = 0) -> LoadSettings:
    return LoadSettings(
        host="127.0.0.1",
        port=port,
        clients=clients,
        requests_per_client=requests or scenario["requests_per_client"],
        mix=scenario["mix"],
        slow_read_ms=scenario.get("slow_read_ms", 0),
        seed=seed,
    )

def run_matrix(arguments: argparse.Namespace) -> List[Dict[str, Any]]:
    rows = []
    for kind in arguments.servers:
        port = free_port()
        process = start_server(kind, port)
        try:
            for scenario_id in arguments.scenarios:
                scenario = SCENARIOS[scenario_id]
                levels = [scenario["fixed_clients"]] if "fixed_clients" in scenario else arguments.concurrency
                for clients in levels:
                    for _ in range(arguments.warmup):
                        asyncio.run(run_load(settings_for(scenario, port, clients, seed=999, requests=1)))
                    for repeat in range(1, arguments.repeats + 1):
                        result = asyncio.run(run_load(settings_for(scenario, port, clients, seed=repeat)))
                        summary = summarise_run(result)
                        row = {"server": kind, "scenario": scenario_id, "title": scenario["title"],
                               "clients": clients, "repeat": repeat, **summary}
                        rows.append(row)
                        print(f"{kind:8} {scenario_id} clients={clients:3} repeat={repeat} "
                              f"rps={summary['throughput_rps']:8} p95={summary['latency_ms']['p95']:9}ms "
                              f"ok={summary['successful']}/{summary['total']} outcomes={summary['outcomes']}",
                              flush=True)
        finally:
            stop_server(process)
    return rows

def aggregate(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["server"], row["scenario"], row["clients"]), []).append(row)
    summary = []
    for (server, scenario, clients), group in groups.items():

        def mean(section: str, name: str) -> float:
            return round(statistics.mean(row[section][name] for row in group), 2)

        summary.append({
            "server": server,
            "scenario": scenario,
            "clients": clients,
            "repeats": len(group),
            "throughput_rps": round(statistics.mean(row["throughput_rps"] for row in group), 2),
            "throughput_stdev": round(statistics.pstdev(row["throughput_rps"] for row in group), 2),
            "avg_ms": mean("latency_ms", "average"),
            "p50_ms": mean("latency_ms", "p50"),
            "p95_ms": mean("latency_ms", "p95"),
            "p99_ms": mean("latency_ms", "p99"),
            "max_ms": max(row["latency_ms"]["max"] for row in group),
            "queue_p50_ms": mean("server_queue_ms", "p50"),
            "queue_p95_ms": mean("server_queue_ms", "p95"),
            "run_p50_ms": mean("server_run_ms", "p50"),
            "run_p95_ms": mean("server_run_ms", "p95"),
            "total": sum(row["total"] for row in group),
            "successful": sum(row["successful"] for row in group),
            "failed": sum(row["failed"] for row in group),
            "cancelled": sum(row["cancelled"] for row in group),
            "timed_out": sum(row["timed_out"] for row in group),
            "rejected": sum(row["rejected"] for row in group),
        })
    return summary

def total_memory_bytes() -> int:
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                        ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.total
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0

def write_outputs(rows: List[Dict[str, Any]], summary: List[Dict[str, Any]], output_dir: Path,
                  arguments: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "memory_gib": round(total_memory_bytes() / 2 ** 30, 1),
        "server_options": SERVER_OPTIONS,
        "servers": arguments.servers,
        "concurrency": arguments.concurrency,
        "repeats": arguments.repeats,
        "warmup_runs": arguments.warmup,
        "scenarios": {key: SCENARIOS[key] for key in arguments.scenarios},
        "load_defaults": {name: value for name, value in vars(LoadSettings("", 0, 0, 0, {})).items()
                          if name not in ("host", "port", "clients", "requests_per_client", "mix", "api_key")},
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump({"environment": environment, "runs": rows, "summary": summary}, handle, indent=2)
    columns = list(summary[0]) if summary else []
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    with open(output_dir / "comparison.md", "w", encoding="utf-8") as handle:
        handle.write(comparison_table(summary))

def comparison_table(summary: List[Dict[str, Any]]) -> str:
    index = {(row["server"], row["scenario"], row["clients"]): row for row in summary}
    keys = sorted({(row["scenario"], row["clients"]) for row in summary})
    lines = [
        "| Scenario | Clients | Threaded req/s | Async req/s | Threaded p95 ms | Async p95 ms | Threaded ok | Async ok |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scenario, clients in keys:
        threaded = index.get(("threaded", scenario, clients))
        asynchronous = index.get(("async", scenario, clients))
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            scenario, clients,
            threaded["throughput_rps"] if threaded else "-",
            asynchronous["throughput_rps"] if asynchronous else "-",
            threaded["p95_ms"] if threaded else "-",
            asynchronous["p95_ms"] if asynchronous else "-",
            f"{threaded['successful']}/{threaded['total']}" if threaded else "-",
            f"{asynchronous['successful']}/{asynchronous['total']}" if asynchronous else "-",
        ))
    return "\n".join(lines) + "\n"

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--servers", type=lambda text: text.split(","), default=["threaded", "async"])
    parser.add_argument("--scenarios", type=lambda text: text.upper().split(","), default=list(SCENARIOS))
    parser.add_argument("--concurrency", type=lambda text: [int(part) for part in text.split(",")], default=[1, 10, 25, 50, 100])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "bench" / "results")
    arguments = parser.parse_args()
    rows = run_matrix(arguments)
    summary = aggregate(rows)
    write_outputs(rows, summary, arguments.output_dir, arguments)
    print(comparison_table(summary))
    return 0

if __name__ == "__main__":
    sys.exit(main())
