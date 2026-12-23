"""Agent and parallelism benchmarks that do not use a live model unless asked.

Deterministic cases use a scripted model and tools with controlled delays.
Live model comparison is a separate command so inference time is not mixed into
the runtime-only numbers.

    python -B -m bench.agent_runtime
    python -B -m bench.agent_runtime --live --llm-provider ollama --llm-model qwen3:8b
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.execution_manager import LocalRuntimeBackend
from agent.model_adapter import ModelAdapter, ScriptedModel, build_model_adapter, text_reply, tool_reply
from agent.models import AgentRequest
from agent.policy import AgentPolicy
from agent.service import AgentService
from runtime.config import ServerConfig
from runtime.engine import Runtime
from runtime.registry import ToolRegistry
from tests.helpers import make_config, make_runtime
from tools.agent_tools import register


class DelayModel(ModelAdapter):
    provider = "scripted"

    def __init__(self, steps):
        super().__init__("scripted")
        self.inner = ScriptedModel(steps)

    async def complete(self, messages, tools, model=None, on_text=None, timeout=None):
        return await self.inner.complete(messages, tools, model, on_text, timeout)

def durations(result) -> Dict[str, float]:
    model = sum(entry.get("duration_seconds", 0) for entry in result.trace if entry.get("event") == "model_response")
    tools = sum(call.get("duration_seconds", 0) for call in result.tool_calls)
    queue = sum(call.get("queue_seconds") or 0 for call in result.tool_calls)
    return {
        "end_to_end_seconds": round(result.duration, 4),
        "model_seconds": round(model, 4),
        "tool_seconds": round(tools, 4),
        "queue_seconds": round(queue, 4),
        "tool_calls": len(result.tool_calls),
        "iterations": result.iterations,
        "tokens": result.usage.total,
        "status": result.status,
    }

def overlap_window(result) -> Dict[str, Any]:
    started = {}
    windows = []
    for entry in result.trace:
        if entry["event"] == "tool_started":
            started[entry["call_id"]] = entry["at"]
        elif entry["event"] == "tool_completed" and entry["call_id"] in started:
            windows.append((entry["call_id"], entry["tool"], started[entry["call_id"]], entry["at"]))
    overlapping = 0
    for index, left in enumerate(windows):
        for right in windows[index + 1:]:
            if left[2] < right[3] and right[2] < left[3]:
                overlapping += 1
    return {"windows": windows, "overlapping_pairs": overlapping}

async def run_one(service: AgentService, task: str) -> Any:
    return await service.run(AgentRequest(task))

def scripted_cases(runtime: Runtime) -> List[Dict[str, Any]]:
    backend = [LocalRuntimeBackend(runtime)]
    policy = AgentPolicy(timeout=30, model_timeout=10, approval="none")
    cases = []

    async def measure(name: str, steps, copies: int = 1) -> Dict[str, Any]:
        service = AgentService(DelayModel(steps * copies), backend, policy, max_tasks=max(8, copies))
        started = time.perf_counter()
        results = await asyncio.gather(*(run_one(service, name) for _ in range(copies)))
        wall = time.perf_counter() - started
        service.close()
        return {
            "name": name,
            "copies": copies,
            "wall_seconds": round(wall, 4),
            "success_rate": round(sum(result.status == "completed" for result in results) / len(results), 3),
            "tasks": [durations(result) | {"overlap": overlap_window(result)} for result in results],
        }

    loop = asyncio.new_event_loop()
    try:
        cases.append(loop.run_until_complete(measure("single_tool", [
            tool_reply(("c1", "dataset_maximum", {"values": [3, 1, 7]})),
            text_reply("7"),
        ])))
        cases.append(loop.run_until_complete(measure("three_independent", [
            tool_reply(("a", "dataset_maximum", {"values": [3, 1, 7]}),
                       ("b", "dataset_average", {"values": [3, 1, 7]}),
                       ("c", "check_database", {"latency_ms": 200})),
            text_reply("done"),
        ])))
        cases.append(loop.run_until_complete(measure("three_sequential", [
            tool_reply(("read", "read_document", {"name": "incident-notes"})),
            tool_reply(("count", "analyse_text", {"text": "one. two."})),
            tool_reply(("max", "dataset_maximum", {"values": [3, 1, 7]})),
            text_reply("done"),
        ])))
        cases.append(loop.run_until_complete(measure("mixed", [
            tool_reply(("read", "read_document", {"name": "incident-notes"}),
                       ("max", "dataset_maximum", {"values": [3, 1, 7]}),
                       ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
            text_reply("done"),
        ])))
        cases.append(loop.run_until_complete(measure("five_tasks", [
            tool_reply(("c1", "dataset_maximum", {"values": [1, 2]})),
            text_reply("2"),
        ], copies=5)))
        cases.append(loop.run_until_complete(measure("ten_tasks", [
            tool_reply(("c1", "dataset_maximum", {"values": [1, 2]})),
            text_reply("2"),
        ], copies=10)))
        cases.append(loop.run_until_complete(measure("failure_recovery", [
            tool_reply(("c1", "read_document", {"name": "board-minutes"})),
            tool_reply(("c2", "read_document", {"name": "incident-notes"})),
            text_reply("recovered"),
        ])))
    finally:
        loop.close()
    return cases

def parallelism_probe() -> Dict[str, Any]:
    runtime = make_runtime(make_config(tool_set="agent", execution_timeout=5.0))
    runtime.executor.warm_up()
    backend = [LocalRuntimeBackend(runtime)]
    policy = AgentPolicy(timeout=20, model_timeout=10, approval="none")
    try:
        sequential = AgentService(DelayModel([
            tool_reply(("c1", "check_database", {"latency_ms": 400})),
            tool_reply(("c2", "check_database", {"latency_ms": 400})),
            text_reply("done"),
        ]), backend, policy)
        parallel = AgentService(DelayModel([
            tool_reply(("c1", "check_database", {"latency_ms": 400}),
                       ("c2", "check_database", {"latency_ms": 400})),
            text_reply("done"),
        ]), backend, policy)
        dependent = AgentService(DelayModel([
            tool_reply(("read", "read_document", {"name": "incident-notes"}),
                       ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
            text_reply("done"),
        ]), backend, policy)
        seq = asyncio.run(sequential.run(AgentRequest("sequential delays")))
        par = asyncio.run(parallel.run(AgentRequest("parallel delays")))
        dep = asyncio.run(dependent.run(AgentRequest("dependent")))
        sequential.close(); parallel.close(); dependent.close()
    finally:
        runtime.shutdown(1.0)
    return {
        "sequential_seconds": round(seq.duration, 4),
        "parallel_seconds": round(par.duration, 4),
        "dependent_seconds": round(dep.duration, 4),
        "sequential_overlap": overlap_window(seq),
        "parallel_overlap": overlap_window(par),
        "dependent_order": [
            (entry["event"], entry.get("tool"), entry.get("status"), entry.get("at"))
            for entry in dep.trace if entry["event"] in ("tool_started", "tool_completed")
        ],
        "measured_speedup": round(seq.duration / par.duration, 3) if par.duration else None,
    }

def live_compare(model: str, provider: str, timeout: float) -> Dict[str, Any]:
    from agent.evaluation import run_all
    from runtime.config import llm_base_url
    rows = []
    for effort in ("", "none"):
        config = ServerConfig(llm_provider=provider, llm_model=model,
                              llm_base_url=llm_base_url(provider, None), llm_timeout=timeout,
                              llm_reasoning_effort=effort)
        adapter = build_model_adapter(config)
        adapter.check_ready()
        policy = AgentPolicy(max_iterations=6, timeout=900.0, model_timeout=timeout)
        report = run_all(lambda scenario, adapter=adapter: adapter, live=True, policy=policy)
        rows.append({
            "reasoning_effort": effort or "default",
            "passed": report["summary"]["passed"],
            "scenarios": report["summary"]["scenarios"],
            "checks_passed": report["summary"]["checks_passed"],
            "total_tokens": report["summary"]["total_tokens"],
            "total_duration_ms": report["summary"]["total_duration_ms"],
            "tool_selection_accuracy": report["summary"]["tool_selection_accuracy"],
            "scenarios_detail": [
                {"scenario": row["scenario"], "passed": row["passed"], "tokens": row["tokens"],
                 "duration_ms": row["duration_ms"], "failed_checks": row["failed_checks"],
                 "errors": row["errors"]}
                for row in report["scenarios"]
            ],
        })
    return {"model": model, "provider": provider, "comparisons": rows}

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--llm-provider", default="ollama")
    parser.add_argument("--llm-model", default="qwen3:8b")
    parser.add_argument("--llm-timeout", type=float, default=180.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "bench" / "results" / "agent-runtime")
    args = parser.parse_args(argv)
    runtime = make_runtime(make_config(tool_set="agent"))
    runtime.executor.warm_up()
    try:
        report = {
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "live" if args.live else "scripted",
            "scripted_cases": scripted_cases(runtime),
            "parallelism": parallelism_probe(),
        }
    finally:
        runtime.shutdown(1.0)
    if args.live:
        report["model_comparison"] = live_compare(args.llm_model, args.llm_provider, args.llm_timeout)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "model_comparison"}, indent=2)[:4000])
    if args.live:
        print(json.dumps(report["model_comparison"], indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
