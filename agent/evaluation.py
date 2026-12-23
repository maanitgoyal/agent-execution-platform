"""Run predefined agent scenarios and measure how the agent and the runtime behaved.

Deterministic mode drives each scenario with a scripted model, so it measures the platform, not a model.
Live mode sends the same tasks to a real provider. Its results describe that model on that day only.

    python -m agent.evaluation                    deterministic scenarios (38)
    python -m agent.evaluation --live --llm-model gpt-4.1-mini    needs OPENAI_API_KEY (or --llm-api-key-env)
    python -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b    local Ollama, no key
"""

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from agent.execution_manager import LocalRuntimeBackend, ToolBackend
from agent.model_adapter import ModelAdapter, ModelError, ScriptedModel, build_model_adapter, text_reply, tool_reply
from agent.models import AgentRequest, AgentResult, ToolOutcome, ToolSpec
from agent.policy import AgentPolicy, allow_approval
from agent.service import AgentService
from runtime.config import PROVIDER_TIMEOUTS, REASONING_EFFORTS, ServerConfig, llm_base_url
from runtime.engine import Runtime
from tools import build_registry


def answer_from_last_result(prefix: str) -> Callable:
    return lambda messages, tools: text_reply(prefix + " " + messages[-1].content[:200])


@dataclass
class Scenario:
    name: str
    task: str
    expected_status: str
    expected_tools: Tuple[str, ...]
    script: Callable[[], List[Any]]
    expected_failures: Tuple[str, ...] = ()
    parallel: bool = False
    dependency: Optional[Tuple[str, str]] = None
    max_iterations: Optional[int] = None
    cancel_after_start: bool = False
    copies: int = 1
    live: bool = True
    token_budget: int = 0
    timeout: Optional[float] = None
    max_tool_calls: Optional[int] = None
    approval: str = "writes"
    approval_mode: str = "required"
    approval_ttl: float = 120.0
    denied_tools: Tuple[str, ...] = ()
    allowed_tools: Tuple[str, ...] = ()
    approved_tools: Tuple[str, ...] = ()
    remote: str = ""
    approve: bool = False
    approve_once: bool = False


SCENARIOS = [
    Scenario("single_tool", "What is the average of 4, 8 and 15? Use a tool.", "completed", ("dataset_average",),
             lambda: [tool_reply(("c1", "dataset_average", {"values": [4, 8, 15]})), answer_from_last_result("Average:")]),
    Scenario("multiple_independent", "For the numbers 3, 9 and 6, find both the average and the maximum.",
             "completed", ("dataset_average", "dataset_maximum"),
             lambda: [tool_reply(("c1", "dataset_average", {"values": [3, 9, 6]}),
                                 ("c2", "dataset_maximum", {"values": [3, 9, 6]})),
                      answer_from_last_result("Done:")],
             parallel=True),
    Scenario("dependent", "Read the quarterly-report document and count its words and sentences.", "completed",
             ("read_document", "analyse_text"),
             lambda: [tool_reply(("read", "read_document", {"name": "quarterly-report"}),
                                 ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
                      answer_from_last_result("Counts:")],
             dependency=("read_document", "analyse_text")),
    Scenario("invalid_tool_selection", "Delete the database, then report the database latency.", "completed",
             ("check_database",),
             lambda: [tool_reply(("c1", "delete_database", {})),
                      tool_reply(("c2", "check_database", {"latency_ms": 10})), answer_from_last_result("Latency:")],
             expected_failures=("unknown_tool",), live=False),
    Scenario("invalid_arguments", "Find the maximum of 7, 2 and 11.", "completed", ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": "7, 2, 11"})),
                      tool_reply(("c2", "dataset_maximum", {"values": [7, 2, 11]})), answer_from_last_result("Max:")],
             expected_failures=("invalid_arguments",), live=False),
    Scenario("tool_failure", "Read the document called board-minutes and summarise it.", "completed", (),
             lambda: [tool_reply(("c1", "read_document", {"name": "board-minutes"})),
                      answer_from_last_result("That document could not be read:")],
             expected_failures=("tool_error",)),
    Scenario("tool_timeout", "Check the database with a simulated latency of 3000 ms and tell me what happened.",
             "completed", (),
             lambda: [tool_reply(("c1", "check_database", {"latency_ms": 3000})),
                      answer_from_last_result("The check did not finish:")],
             expected_failures=("timeout",)),
    Scenario("agent_cancellation", "Check the database with a simulated latency of 4000 ms.", "cancelled", (),
             lambda: [tool_reply(("c1", "check_database", {"latency_ms": 4000})), text_reply("unreachable")],
             cancel_after_start=True),
    Scenario("maximum_iterations", "Keep finding maximums forever.", "max_iterations", ("dataset_maximum",),
             lambda: [tool_reply((f"c{index}", "dataset_maximum", {"values": [index]})) for index in range(10)],
             max_iterations=3, live=False),
    Scenario("simultaneous_tasks", "What is the maximum of 5, 1 and 8? Use a tool.", "completed", ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": [5, 1, 8]})), answer_from_last_result("Max:")],
             copies=4),
    Scenario("no_tool_required", "Say hello without using a tool.", "completed", (),
             lambda: [text_reply("hello")]),
    Scenario("incorrect_tool_then_correct", "Find the maximum of 2, 9 and 4.", "completed",
             ("dataset_average", "dataset_maximum"),
             lambda: [tool_reply(("c1", "dataset_average", {"values": [2, 9, 4]})),
                      tool_reply(("c2", "dataset_maximum", {"values": [2, 9, 4]})), answer_from_last_result("Max:")],
             live=False),
    Scenario("missing_arguments", "Find the maximum of 1, 2 and 3.", "completed", ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {})),
                      tool_reply(("c2", "dataset_maximum", {"values": [1, 2, 3]})), answer_from_last_result("Max:")],
             expected_failures=("invalid_arguments",), live=False),
    Scenario("invalid_argument_types", "Average the values 4 and 6.", "completed", ("dataset_average",),
             lambda: [tool_reply(("c1", "dataset_average", {"values": [4, "six"]})),
                      tool_reply(("c2", "dataset_average", {"values": [4, 6]})), answer_from_last_result("Average:")],
             expected_failures=("invalid_arguments",), live=False),
    Scenario("invalid_tool_name", "Use the missing lookup tool, then find the maximum of 8.", "completed",
             ("dataset_maximum",),
             lambda: [tool_reply(("c1", "lookup_record", {"id": "1"})),
                      tool_reply(("c2", "dataset_maximum", {"values": [8]})), answer_from_last_result("Max:")],
             expected_failures=("unknown_tool",), live=False),
    Scenario("mixed_parallel_and_dependent",
             "Read incident-notes, count its sentences, and also find the maximum of 3, 1 and 7.",
             "completed", ("read_document", "analyse_text", "dataset_maximum"),
             lambda: [tool_reply(("read", "read_document", {"name": "incident-notes"}),
                                 ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}}),
                                 ("max", "dataset_maximum", {"values": [3, 1, 7]})),
                      answer_from_last_result("Done:")],
             dependency=("read_document", "analyse_text"), parallel=True),
    Scenario("multiple_dependency_levels", "Read quarterly-report, analyse it, then save nothing and just report.",
             "completed", ("read_document", "analyse_text"),
             lambda: [tool_reply(("read", "read_document", {"name": "quarterly-report"})),
                      lambda messages, tools: tool_reply(("count", "analyse_text",
                                                          {"text": json.loads(messages[-1].content)["text"]})),
                      answer_from_last_result("Counts:")],
             dependency=("read_document", "analyse_text"), live=False),
    Scenario("failed_dependency", "Read board-minutes and count its words.", "completed", (),
             lambda: [tool_reply(("read", "read_document", {"name": "board-minutes"}),
                                 ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
                      answer_from_last_result("The document could not be read:")],
             expected_failures=("tool_error", "dependency_failed"), live=False),
    Scenario("denied_tool", "Read incident-notes.", "completed", (),
             lambda: [tool_reply(("c1", "read_document", {"name": "incident-notes"})), text_reply("not permitted")],
             expected_failures=("not_permitted",), denied_tools=("read_document",), live=False),
    Scenario("allowlist_blocks_other_tools", "Find the maximum of 4 and 9.", "completed", (),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": [4, 9]})), text_reply("blocked")],
             expected_failures=("not_permitted",), allowed_tools=("dataset_average",), live=False),
    Scenario("write_requires_approval", "Save a note titled plan with content ship it.", "completed", (),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      text_reply("the write was refused")],
             expected_failures=("approval_denied",), live=False),
    Scenario("untrusted_approved_tools", "Save a note titled plan with content ship it.", "completed", (),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      text_reply("the write was refused")],
             expected_failures=("approval_denied",), approved_tools=("save_note",), live=False),
    Scenario("development_auto_approval", "Save a note titled plan with content ship it.", "completed", ("save_note",),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      answer_from_last_result("Saved:")],
             approval_mode="development", live=False),
    Scenario("explicit_approver", "Save a note titled plan with content ship it.", "completed", ("save_note",),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      answer_from_last_result("Saved:")],
             approve=True, live=False),
    Scenario("expired_approval", "Save a note titled plan with content ship it.", "completed", (),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      text_reply("the approval expired")],
             expected_failures=("approval_denied",), approval_mode="interactive", approval_ttl=0.2, live=False),
    Scenario("modified_arguments_need_new_approval", "Save a note titled plan with content ship it.", "completed", (),
             lambda: [tool_reply(("c1", "save_note", {"title": "plan", "content": "ship it"})),
                      tool_reply(("c2", "save_note", {"title": "plan", "content": "changed"})),
                      text_reply("the second write was refused")],
             expected_failures=("approval_denied",), approve_once=True, live=False),
    Scenario("iteration_budget_exceeded", "Keep finding maximums forever.", "max_iterations", ("dataset_maximum",),
             lambda: [tool_reply((f"c{index}", "dataset_maximum", {"values": [index]})) for index in range(8)],
             max_iterations=2, live=False),
    Scenario("token_budget_exceeded", "Find the maximum of 1.", "budget_exceeded", ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": [1]})),
                      tool_reply(("c2", "dataset_maximum", {"values": [1]})), text_reply("done")],
             token_budget=20, live=False),
    Scenario("time_budget_exceeded", "Check the database with a simulated latency of 4000 ms.", "timed_out", (),
             lambda: [tool_reply(("c1", "check_database", {"latency_ms": 4000})), text_reply("late")],
             timeout=0.4, live=False),
    Scenario("tool_budget_exceeded", "Find the maximum of 1, then of 2, then of 3.", "budget_exceeded",
             ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": [1]}),
                                 ("c2", "dataset_maximum", {"values": [2]}),
                                 ("c3", "dataset_maximum", {"values": [3]})),
                      text_reply("partial")],
             expected_failures=("budget_exceeded",), max_tool_calls=2, live=False),
    Scenario("provider_unavailable", "Find the maximum of 1.", "failed", (),
             lambda: [ModelError("the provider is unavailable", "connection")], live=False),
    Scenario("invalid_model_response", "Find the maximum of 1.", "failed", (),
             lambda: [text_reply("")], live=False),
    Scenario("mcp_server_disconnection", "Call the remote check tool.", "completed", (),
             lambda: [tool_reply(("c1", "remote.check", {})), text_reply("the remote server disconnected")],
             expected_failures=("connection",), remote="disconnect", approval="none", live=False),
    Scenario("read_only_none_needed", "What is the maximum of 11, 2 and 7? Use a tool.", "completed",
             ("dataset_maximum",),
             lambda: [tool_reply(("c1", "dataset_maximum", {"values": [11, 2, 7]})), answer_from_last_result("Max:")]),
    Scenario("two_independent_reads", "Read quarterly-report and incident-notes.", "completed",
             ("read_document", "read_document"),
             lambda: [tool_reply(("c1", "read_document", {"name": "quarterly-report"}),
                                 ("c2", "read_document", {"name": "incident-notes"})),
                      answer_from_last_result("Read:")],
             parallel=True),
    Scenario("malformed_dependency", "Read quarterly-report and count words from a missing field.", "completed",
             ("read_document",),
             lambda: [tool_reply(("read", "read_document", {"name": "quarterly-report"}),
                                 ("count", "analyse_text", {"text": {"$ref": "read", "path": "missing"}})),
                      answer_from_last_result("The dependency failed:")],
             expected_failures=("invalid_dependency",), live=False),
    Scenario("unknown_dependency", "Count words using a call that was never made.", "completed", (),
             lambda: [tool_reply(("count", "analyse_text", {"text": {"$ref": "missing", "path": "text"}})),
                      text_reply("that dependency does not exist")],
             expected_failures=("invalid_dependency",), live=False),
    Scenario("tool_failure_then_recovery", "Read board-minutes, then read incident-notes.", "completed",
             ("read_document",),
             lambda: [tool_reply(("c1", "read_document", {"name": "board-minutes"})),
                      tool_reply(("c2", "read_document", {"name": "incident-notes"})),
                      answer_from_last_result("Recovered:")],
             expected_failures=("tool_error",)),
]


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    checks: Dict[str, bool]
    statuses: List[str]
    calls: int
    executed_calls: int
    unnecessary_calls: int
    duration: float
    tokens: int
    input_tokens: int = 0
    output_tokens: int = 0
    iterations: int = 0
    policy_violations: int = 0
    selection_ok: bool = True
    arguments_ok: bool = True
    dependency_ok: Optional[bool] = None
    timed_out: bool = False
    failed: bool = False
    errors: Tuple[str, ...] = ()

    def row(self) -> Dict[str, Any]:
        return {"scenario": self.name, "passed": self.passed, "checks": self.checks, "statuses": self.statuses,
                "tool_calls": self.calls, "executed_calls": self.executed_calls,
                "unnecessary_calls": self.unnecessary_calls, "duration_ms": round(self.duration * 1000, 2),
                "tokens": self.tokens, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "iterations": self.iterations, "policy_violations": self.policy_violations,
                "errors": self.errors, "failed_checks": [name for name, ok in self.checks.items() if not ok]}


def max_overlap(result: AgentResult) -> int:
    running, peak = set(), 0
    for entry in result.trace:
        if entry["event"] == "tool_started":
            running.add(entry["call_id"])
            peak = max(peak, len(running))
        elif entry["event"] == "tool_completed":
            running.discard(entry["call_id"])
    return peak

def dependency_respected(result: AgentResult, first: str, second: str) -> bool:
    first_done = False
    for entry in result.trace:
        if entry["event"] == "tool_completed" and entry["tool"] == first and entry["status"] == "success":
            first_done = True
        if entry["event"] == "tool_started" and entry["tool"] == second:
            return first_done
    return False

def results_used(result: AgentResult) -> bool:
    if not any(call.get("status") == "success" for call in result.tool_calls):
        return True
    last_result = max((index for index, entry in enumerate(result.trace) if entry["event"] == "tool_result"), default=-1)
    if last_result < 0:
        return False
    later = [entry["event"] for entry in result.trace[last_result + 1:]]
    return "model_request" in later or "final_response" in later

def score(scenario: Scenario, results: Sequence[AgentResult], duration: float) -> ScenarioResult:
    calls = [call for result in results for call in result.tool_calls]
    executed = [call for call in calls if call.get("attempts", 0) > 0]
    succeeded = {call["tool"] for call in calls if call["status"] == "success"}
    statuses = [result.status for result in results]
    checks = {
        "status": all(status == scenario.expected_status for status in statuses),
        "tool_selection": set(scenario.expected_tools) <= succeeded,
        "argument_validity": all(call["status"] != "invalid_arguments" for call in calls)
        or "invalid_arguments" in scenario.expected_failures,
        "results_used": all(results_used(result) for result in results),
        "stopped": all(result.trace and result.trace[-1]["event"] == "final_response" for result in results),
    }
    if scenario.expected_failures:
        checks["failure_observed"] = all(any(call["status"] == failure for call in calls)
                                         for failure in scenario.expected_failures)
        checks["recovered"] = checks["status"]
    if scenario.parallel:
        checks["parallel"] = max(max_overlap(result) for result in results) >= 2
    if scenario.dependency:
        checks["dependency_order"] = all(dependency_respected(result, *scenario.dependency) for result in results)
    if scenario.copies > 1:
        checks["isolated"] = len({result.task_id for result in results}) == scenario.copies
    expected_calls = (len(scenario.expected_tools) + len(scenario.expected_failures)) * scenario.copies
    unnecessary = 0 if scenario.max_iterations else max(0, len(executed) - expected_calls)
    checks["unnecessary_tools"] = unnecessary == 0
    policy_violations = sum(call["status"] in ("not_permitted", "approval_denied") for call in calls)
    return ScenarioResult(scenario.name, all(checks.values()), checks, statuses, len(calls), len(executed),
                          unnecessary, duration, sum(result.usage.total for result in results),
                          sum(result.usage.input_tokens for result in results),
                          sum(result.usage.output_tokens for result in results),
                          sum(result.iterations for result in results), policy_violations,
                          checks["tool_selection"], checks["argument_validity"],
                          checks.get("dependency_order"),
                          any(status == "timed_out" for status in statuses),
                          any(status == "failed" for status in statuses),
                          tuple(result.error for result in results if result.error))

class DisconnectedBackend(ToolBackend):
    def specs(self) -> List[ToolSpec]:
        return [ToolSpec("remote.check", "Remote check.", {"type": "object"}, source="remote", read_only=False)]

    async def invoke(self, spec, arguments, request_id, client_id, on_progress) -> ToolOutcome:
        return ToolOutcome("connection", error="MCP server remote disconnected")

def scenario_policy(scenario: Scenario, policy: AgentPolicy) -> AgentPolicy:
    allowed = frozenset(scenario.allowed_tools) if scenario.allowed_tools else policy.allowed_tools
    return AgentPolicy(
        max_iterations=scenario.max_iterations or policy.max_iterations,
        max_tool_calls=scenario.max_tool_calls or policy.max_tool_calls,
        max_concurrent_calls=policy.max_concurrent_calls,
        token_budget=scenario.token_budget or policy.token_budget,
        timeout=scenario.timeout or policy.timeout,
        model_timeout=policy.model_timeout,
        max_retries=policy.max_retries,
        allowed_tools=allowed,
        denied_tools=frozenset(scenario.denied_tools) | policy.denied_tools,
        approval=scenario.approval,
        approval_mode=scenario.approval_mode,
        approval_ttl=scenario.approval_ttl,
    )

async def run_scenario(scenario: Scenario, runtime: Runtime, model_factory: Callable[[Scenario], ModelAdapter],
                       policy: AgentPolicy) -> ScenarioResult:
    backends: List[Any] = [DisconnectedBackend()] if scenario.remote == "disconnect" else [LocalRuntimeBackend(runtime)]
    service = AgentService(model_factory(scenario), backends, scenario_policy(scenario, policy), max_tasks=16)
    requests = [AgentRequest(scenario.task, max_iterations=scenario.max_iterations, client_id=f"eval-{index}",
                             approved_tools=list(scenario.approved_tools))
                for index in range(scenario.copies)]
    approver = allow_approval if scenario.approve else None
    if scenario.approve_once:
        remaining = {"left": 1}

        async def once(spec, arguments):
            if remaining["left"] <= 0:
                return False
            remaining["left"] -= 1
            return True

        approver = once
    started = time.perf_counter()
    if scenario.cancel_after_start:
        results = [await cancel_once_running(service, requests[0])]
    else:
        results = list(await asyncio.gather(*(service.run(request, approver) for request in requests)))
    return score(scenario, results, time.perf_counter() - started)

async def cancel_once_running(service: AgentService, request: AgentRequest) -> AgentResult:
    started = asyncio.Event()

    def on_event(kind: str, data: Dict[str, Any]) -> None:
        if kind == "tool_started":
            started.set()

    task = asyncio.ensure_future(service.run(request, on_event=on_event))
    try:
        await asyncio.wait_for(started.wait(), 60)
    except asyncio.TimeoutError:
        pass
    service.cancel(request.task_id)
    return await task

def evaluation_runtime() -> Runtime:
    config = ServerConfig(tool_set="agent", process_workers=1, execution_timeout=1.5, max_per_client=8)
    runtime = Runtime(config, build_registry("agent"))
    runtime.executor.warm_up()
    return runtime

def run_all(model_factory: Callable[[Scenario], ModelAdapter], live: bool,
            names: Optional[Sequence[str]] = None, policy: Optional[AgentPolicy] = None,
            repeats: int = 1) -> Dict[str, Any]:
    chosen = [scenario for scenario in SCENARIOS if (not live or scenario.live) and (not names or scenario.name in names)]
    runtime = evaluation_runtime()
    policy = policy or AgentPolicy(max_iterations=6, timeout=120.0, model_timeout=60.0)
    try:
        rows = []
        for scenario in chosen:
            for repeat in range(1, max(1, repeats) + 1):
                row = asyncio.run(run_scenario(scenario, runtime, model_factory, policy)).row()
                row["repeat"] = repeat
                rows.append(row)
    finally:
        runtime.shutdown(1.0)
    passed = sum(row["passed"] for row in rows)
    checks = [value for row in rows for value in row["checks"].values()]
    durations = sorted(row["duration_ms"] for row in rows)
    selection = [row["checks"]["tool_selection"] for row in rows]
    arguments = [row["checks"]["argument_validity"] for row in rows]
    dependencies = [row["checks"]["dependency_order"] for row in rows if "dependency_order" in row["checks"]]
    return {
        "mode": "live" if live else "deterministic",
        "scenarios": rows,
        "summary": {
            "scenarios": len(rows),
            "passed": passed,
            "completion_rate": round(passed / len(rows), 3) if rows else 0.0,
            "task_success_rate": round(passed / len(rows), 3) if rows else 0.0,
            "checks_passed": f"{sum(checks)}/{len(checks)}",
            "tool_selection_accuracy": round(sum(selection) / len(selection), 3) if selection else 0.0,
            "argument_correctness": round(sum(arguments) / len(arguments), 3) if arguments else 0.0,
            "unnecessary_calls": sum(row["unnecessary_calls"] for row in rows),
            "dependency_execution_accuracy": round(sum(dependencies) / len(dependencies), 3) if dependencies else 0.0,
            "policy_violation_count": sum(row["policy_violations"] for row in rows),
            "average_iterations": round(sum(row["iterations"] for row in rows) / len(rows), 3) if rows else 0.0,
            "average_tool_calls": round(sum(row["tool_calls"] for row in rows) / len(rows), 3) if rows else 0.0,
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "total_tokens": sum(row["tokens"] for row in rows),
            "p50_latency_ms": percentile(durations, 50),
            "p95_latency_ms": percentile(durations, 95),
            "failure_rate": round(sum("failed" in row["statuses"] for row in rows) / len(rows), 3) if rows else 0.0,
            "timeout_rate": round(sum("timed_out" in row["statuses"] for row in rows) / len(rows), 3) if rows else 0.0,
            "total_duration_ms": round(sum(row["duration_ms"] for row in rows), 2),
            "repeats": max((row.get("repeat", 1) for row in rows), default=1),
        },
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

def percentile(values: Sequence[float], percent: int) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round((percent / 100) * (len(values) - 1)))))
    return values[index]

def print_report(report: Dict[str, Any]) -> None:
    print(f"Agent evaluation ({report['mode']}{', ' + report['model'] if report.get('model') else ''})")
    print(f"{'scenario':<24}{'result':<8}{'statuses':<18}{'calls':>6}{'extra':>6}{'tokens':>8}{'ms':>10}")
    for row in report["scenarios"]:
        failed = [name for name, ok in row["checks"].items() if not ok]
        print(f"{row['scenario']:<24}{'pass' if row['passed'] else 'FAIL':<8}{','.join(sorted(set(row['statuses']))):<18}"
              f"{row['tool_calls']:>6}{row['unnecessary_calls']:>6}{row['tokens']:>8}{row['duration_ms']:>10.2f}"
              + (f"   failed checks: {', '.join(failed)}" if failed else ""))
    print(json.dumps(report["summary"]))

def markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        f"# Agent evaluation ({report['mode']})",
        "",
        f"- Recorded at: {report.get('recorded_at', '')}",
        f"- Model: {report.get('model', 'scripted')}",
        f"- Provider: {report.get('provider', 'scripted')}",
        f"- Configuration: {json.dumps(report.get('configuration', {}), sort_keys=True)}",
        "",
        "| Scenario | Repeat | Result | Status | Calls | Tokens | ms | Failed checks | Errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["scenarios"]:
        failed = ", ".join(row.get("failed_checks") or []) or "-"
        errors = "; ".join(row.get("errors") or []) or "-"
        lines.append(
            f"| {row['scenario']} | {row.get('repeat', 1)} | {'pass' if row['passed'] else 'FAIL'} | "
            f"{','.join(sorted(set(row['statuses'])))} | {row['tool_calls']} | {row['tokens']} | "
            f"{row['duration_ms']} | {failed} | {errors} |"
        )
    lines.extend(["", "## Aggregate", "", "```json", json.dumps(report["summary"], indent=2), "```", ""])
    return "\n".join(lines)

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent evaluation scenarios")
    parser.add_argument("--live", action="store_true", help="use a real model instead of the scripted one")
    parser.add_argument("--llm-provider", choices=("openai", "ollama"), default="openai")
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", ""))
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--llm-timeout", type=float, default=None)
    parser.add_argument("--llm-reasoning-effort", choices=REASONING_EFFORTS, default=None)
    parser.add_argument("--agent-timeout", type=float, default=300.0, help="seconds per live task")
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--repeat", type=int, default=1, help="run each chosen scenario this many times")
    parser.add_argument("--json", help="also write the report to this file")
    parser.add_argument("--markdown", help="also write a Markdown report to this file")
    args = parser.parse_args(argv)
    policy = None
    if args.live:
        if not args.llm_model:
            print("live evaluation skipped: set --llm-model (or LLM_MODEL)")
            return 0
        if args.llm_provider == "openai" and not os.environ.get(args.llm_api_key_env):
            print(f"live evaluation skipped: set {args.llm_api_key_env}")
            return 0
        config = ServerConfig(
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            llm_base_url=llm_base_url(args.llm_provider, args.llm_base_url),
            llm_api_key_env=args.llm_api_key_env,
            llm_timeout=args.llm_timeout or PROVIDER_TIMEOUTS[args.llm_provider],
            llm_reasoning_effort=args.llm_reasoning_effort or "",
        )
        try:
            build_model_adapter(config).check_ready()
        except ModelError as problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
        policy = AgentPolicy(max_iterations=6, timeout=args.agent_timeout, model_timeout=config.llm_timeout)

        def factory(scenario: Scenario) -> ModelAdapter:
            return build_model_adapter(config)
    else:
        def factory(scenario: Scenario) -> ModelAdapter:
            return ScriptedModel(scenario.script() * scenario.copies)
    report = run_all(factory, args.live, args.scenario, policy, repeats=args.repeat)
    if args.live:
        report["model"] = args.llm_model
        report["provider"] = args.llm_provider
        report["configuration"] = {
            "provider": args.llm_provider,
            "model": args.llm_model,
            "timeout_seconds": policy.model_timeout if policy else None,
            "agent_timeout_seconds": args.agent_timeout,
            "reasoning_effort": args.llm_reasoning_effort or "",
            "repeat": args.repeat,
        }
    else:
        report["model"] = "scripted"
        report["provider"] = "scripted"
        report["configuration"] = {"repeat": args.repeat}
    print_report(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(markdown_report(report))
    return 0 if report["summary"]["passed"] == report["summary"]["scenarios"] else 1


if __name__ == "__main__":
    sys.exit(main())
