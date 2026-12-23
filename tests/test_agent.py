"""Deterministic agent tests: a scripted model drives real tool calls through a real runtime."""

import asyncio
import json
import time
import unittest

from agent.context_manager import AgentContext, ContextLimitError, ContextLimits, redact
from agent.execution_manager import LocalRuntimeBackend, ToolBackend
from agent.model_adapter import ModelAdapter, ModelError, ScriptedModel, text_reply, tool_reply
from agent.models import AgentRequest, ModelReply, ToolCallRequest, ToolOutcome, ToolSpec, Usage
from agent.planner import build_plan
from agent.policy import AgentPolicy, Budget
from agent.service import AgentBusy, AgentService
from agent.tool_selector import ToolSelector
from tests.helpers import make_config, make_runtime, wait_until

FAST = {"retry_backoff": 0.01, "retry_backoff_limit": 0.05}


def last_tool_result(messages):
    return json.loads([message for message in messages if message.role == "tool"][-1].content)

def events_of(result, kind):
    return [entry for entry in result.trace if entry["event"] == kind]


class AgentCase(unittest.TestCase):
    runtime_overrides = {}

    def setUp(self):
        self.runtime = make_runtime(make_config(tool_set="agent", **self.runtime_overrides))

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def service(self, steps, model=None, backends=None, max_tasks=8, **policy):
        model = model or ScriptedModel(steps)
        backends = backends or [LocalRuntimeBackend(self.runtime)]
        service = AgentService(model, backends, AgentPolicy(**dict(FAST, **policy)), max_tasks)
        service.attach(self.runtime)
        return model, service

    def run_task(self, service, task="do the task", **request):
        return asyncio.run(service.run(AgentRequest(task, **request)))

    def runtime_requests(self):
        return self.runtime.metrics_snapshot()["requests"]["total"]


class OrchestratorTests(AgentCase):
    def test_single_tool_call_then_final_answer(self):
        model, service = self.service([
            tool_reply(("c1", "dataset_average", {"values": [1, 2, 3, 6]})),
            lambda messages, tools: text_reply(f"The average is {last_tool_result(messages)['average']}."),
        ])
        result = self.run_task(service)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_response, "The average is 3.0.")
        self.assertEqual(result.iterations, 2)
        self.assertEqual([call["status"] for call in result.tool_calls], ["success"])
        self.assertEqual(result.usage.total, 30)
        tool_message = model.requests[1][-1]
        self.assertEqual((tool_message.role, tool_message.tool_call_id), ("tool", "c1"))
        self.assertEqual(self.runtime_requests(), 1)

    def test_model_is_offered_registry_tools_with_schemas(self):
        model, service = self.service([text_reply("Nothing to do.")])
        self.run_task(service)
        self.assertEqual(model.offered_tools[0], sorted(self.runtime.tools.names()))
        self.assertEqual(model.requests[0][0].role, "system")
        self.assertEqual(model.requests[0][1].content, "do the task")

    def test_multiple_iterations_feed_results_forward(self):
        def analyse(messages, tools):
            return tool_reply(("c2", "analyse_text", {"text": last_tool_result(messages)["text"]}))

        model, service = self.service([
            tool_reply(("c1", "read_document", {"name": "incident-notes"})),
            analyse,
            lambda messages, tools: text_reply(f"{last_tool_result(messages)['sentences']} sentences."),
        ])
        result = self.run_task(service)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.iterations, 3)
        self.assertEqual(result.final_response, "4 sentences.")
        self.assertEqual([call["tool"] for call in result.tool_calls], ["read_document", "analyse_text"])

    def test_unknown_tool_is_rejected_before_the_runtime(self):
        model, service = self.service([tool_reply(("c1", "delete_everything", {})), text_reply("Could not.")])
        result = self.run_task(service)
        self.assertEqual(result.tool_calls[0]["status"], "unknown_tool")
        self.assertEqual(self.runtime_requests(), 0)
        self.assertIn("unknown tool", model.requests[1][-1].content)
        self.assertEqual(service.metrics.snapshot()["tool_calls"]["unknown_tool"], 1)

    def test_invalid_arguments_never_reach_the_runtime(self):
        model, service = self.service([
            tool_reply(("c1", "dataset_average", {"values": "1,2,3"}), ("c2", "dataset_average", {})),
            text_reply("Bad arguments."),
        ])
        result = self.run_task(service)
        self.assertEqual([call["status"] for call in result.tool_calls], ["invalid_arguments", "invalid_arguments"])
        self.assertIn("values must be an array", result.tool_calls[0]["error"])
        self.assertIn("missing argument: values", result.tool_calls[1]["error"])
        self.assertEqual(self.runtime_requests(), 0)

    def test_unparseable_arguments_are_rejected(self):
        broken = ModelReply(tool_calls=[ToolCallRequest("c1", "dataset_average", None, "arguments were not valid JSON")],
                            usage=Usage(1, 1))
        _model, service = self.service([broken, text_reply("Sorry.")])
        result = self.run_task(service)
        self.assertEqual(result.tool_calls[0]["status"], "invalid_arguments")
        self.assertEqual(self.runtime_requests(), 0)

    def test_tool_failure_is_reported_to_the_model(self):
        model, service = self.service([
            tool_reply(("c1", "read_document", {"name": "missing"})),
            lambda messages, tools: text_reply("Error: " + last_tool_result(messages)["status"]),
        ])
        result = self.run_task(service)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_response, "Error: tool_error")
        self.assertIn("no document named missing", result.tool_calls[0]["error"])

    def test_iteration_limit_stops_a_looping_model(self):
        looping = [tool_reply((f"c{index}", "dataset_maximum", {"values": [index]})) for index in range(10)]
        model, service = self.service(looping, max_iterations=3)
        result = self.run_task(service)
        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(result.iterations, 3)
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(len(result.tool_calls), 3)

    def test_request_cannot_raise_the_iteration_limit(self):
        looping = [tool_reply((f"c{index}", "dataset_maximum", {"values": [index]})) for index in range(10)]
        _model, service = self.service(looping, max_iterations=2)
        self.assertEqual(self.run_task(service, max_iterations=50).iterations, 2)
        _model, service = self.service(looping, max_iterations=5)
        self.assertEqual(self.run_task(service, max_iterations=1).iterations, 1)

    def test_permanent_model_error_fails_the_task(self):
        model, service = self.service([ModelError("bad key", "auth", 401), text_reply("unreachable")])
        result = self.run_task(service)
        self.assertEqual(result.status, "failed")
        self.assertIn("auth", result.error)
        self.assertEqual(len(model.requests), 1)

    def test_transient_model_error_is_retried(self):
        model, service = self.service([ModelError("slow down", "rate_limit", 429), text_reply("Done.")])
        result = self.run_task(service)
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(service.metrics.snapshot()["model_requests"], {"total": 2, "errors": 1, "retries": 1})

    def test_empty_model_reply_fails_the_task(self):
        _model, service = self.service([ModelReply()])
        self.assertEqual(self.run_task(service).status, "failed")

    def test_cancellation_stops_running_tool_calls(self):
        _model, service = self.service([tool_reply(("c1", "check_database", {"latency_ms": 4000})),
                                        text_reply("unreachable")])
        request = AgentRequest("check the database")

        async def scenario():
            started = asyncio.Event()
            task = asyncio.ensure_future(service.run(
                request, on_event=lambda kind, data: kind == "tool_started" and started.set()))
            await asyncio.wait_for(started.wait(), 5)
            self.assertTrue(service.cancel(request.task_id))
            return await task

        began = time.monotonic()
        result = asyncio.run(scenario())
        self.assertEqual(result.status, "cancelled")
        self.assertEqual([call["status"] for call in result.tool_calls], ["cancelled"])
        self.assertLess(time.monotonic() - began, 3.0)
        self.assertTrue(wait_until(lambda: self.runtime_requests() == 1
                                   and self.runtime.metrics_snapshot()["requests"]["cancelled"] == 1))
        self.assertFalse(service.cancel(request.task_id))
        self.assertEqual(service.describe(request.task_id)["status"], "cancelled")

    def test_overall_deadline_times_out_the_task(self):
        _model, service = self.service([tool_reply(("c1", "check_database", {"latency_ms": 4000}))], timeout=0.5)
        began = time.monotonic()
        result = self.run_task(service)
        self.assertEqual(result.status, "timed_out")
        self.assertLess(time.monotonic() - began, 3.0)
        self.assertTrue(wait_until(lambda: self.runtime.metrics_snapshot()["requests"]["cancelled"] == 1))

    def test_trace_links_model_requests_and_tool_calls_to_the_task(self):
        _model, service = self.service([tool_reply(("c1", "dataset_maximum", {"values": [4, 9]})),
                                        text_reply("9")])
        request = AgentRequest("find the maximum")
        result = asyncio.run(service.run(request))
        self.assertEqual([entry["request_id"] for entry in events_of(result, "model_request")],
                         [f"{request.task_id}.m1", f"{request.task_id}.m2"])
        first = events_of(result, "model_request")[0]
        self.assertEqual(first["provider"], "scripted")
        self.assertGreater(first["estimated_input_tokens"], 0)
        self.assertEqual(first["timeout_kind"], "total")
        self.assertFalse(first["stream"])
        response = events_of(result, "model_response")[0]
        self.assertEqual(response["completion"], "ok")
        self.assertIn("finish_reason", response)
        self.assertFalse(response["cancelled"])
        self.assertTrue(result.tool_calls[0]["job_id"])
        history = service.describe(request.task_id)
        self.assertEqual(history["status"], "completed")
        self.assertEqual([entry["event"] for entry in history["trace"]][-1], "final_response")
        events = [entry["event"] for entry in result.trace]
        for name in ("task_started", "context_prepared", "model_request", "model_response",
                     "tool_selected", "policy_decision", "tool_queued", "tool_started",
                     "tool_completed", "tool_result", "final_response"):
            self.assertIn(name, events)

    def test_agent_metrics_join_the_runtime_metrics(self):
        _model, service = self.service([tool_reply(("c1", "dataset_maximum", {"values": [1]})), text_reply("1")])
        self.run_task(service)
        agents = self.runtime.metrics_snapshot()["agents"]
        self.assertEqual(agents["tasks"]["completed"], 1)
        self.assertEqual(agents["tool_calls"]["succeeded"], 1)
        self.assertEqual(agents["model_requests"]["total"], 2)
        self.assertEqual(agents["tokens"], 30)


class ContextTests(unittest.TestCase):
    def test_window_drops_whole_old_exchanges(self):
        context = AgentContext("agt_1", "task", ContextLimits(max_messages=6))
        for index in range(4):
            context.add_assistant(tool_reply((f"c{index}", "tool", {})))
            context.add_tool_result(ToolCallRequest(f"c{index}", "tool", {}), ToolOutcome("success", index))
        window = context.window()
        self.assertEqual([message.role for message in window], ["system", "user", "system", "assistant", "tool"])
        self.assertEqual(window[3].tool_calls[0].call_id, window[4].tool_call_id)
        self.assertIn("3 earlier steps", window[2].content)
        self.assertIn("c0:tool", window[2].content)

    def test_token_limit_drops_old_turns_and_keeps_call_pairs(self):
        context = AgentContext("agt_1", "task", ContextLimits(max_tokens=400, reserve_output_tokens=20, max_messages=60))
        for index in range(4):
            context.add_assistant(tool_reply((f"c{index}", "tool", {"n": index})))
            context.add_tool_result(ToolCallRequest(f"c{index}", "tool", {}), ToolOutcome("success", {"id": f"job-{index}", "n": index}))
        window = context.window()
        self.assertEqual(window[0].role, "system")
        self.assertEqual(window[1].content, "task")
        roles = [message.role for message in window]
        self.assertEqual(roles[-2:], ["assistant", "tool"])
        self.assertEqual(window[-2].tool_calls[0].call_id, window[-1].tool_call_id)

    def test_minimum_context_that_cannot_fit_is_rejected(self):
        context = AgentContext("agt_1", "task", ContextLimits(max_tokens=8, reserve_output_tokens=4))
        with self.assertRaises(ContextLimitError):
            context.window()

    def test_long_results_are_truncated(self):
        context = AgentContext("agt_1", "task", ContextLimits(max_result_chars=50))
        context.add_tool_result(ToolCallRequest("c1", "tool", {}), ToolOutcome("success", "x" * 500))
        self.assertIn("[truncated 450 characters]", context.messages[-1].content)

    def test_sensitive_arguments_are_redacted(self):
        cleaned = redact({"user": "ann", "password": "hunter2", "nested": {"api_key": "sk-1"}, "big": "y" * 500})
        self.assertEqual(cleaned["password"], "[redacted]")
        self.assertEqual(cleaned["nested"]["api_key"], "[redacted]")
        self.assertEqual(len(cleaned["big"]), 203)

    def test_contexts_are_not_shared_between_tasks(self):
        first, second = AgentContext("a", "one"), AgentContext("b", "two")
        first.add_user("extra")
        self.assertEqual(len(second.messages), 2)


class ConcurrencyTests(AgentCase):
    def test_independent_calls_in_one_reply_run_concurrently(self):
        calls = [(f"c{index}", "check_database", {"latency_ms": 600}) for index in range(3)]
        _model, service = self.service([tool_reply(*calls), text_reply("All reachable.")])
        began = time.monotonic()
        result = self.run_task(service)
        elapsed = time.monotonic() - began
        self.assertLess(elapsed, 1.4)
        self.assertTrue(all(call["duration_seconds"] >= 0.6 for call in result.tool_calls))
        self.assertEqual({call["status"] for call in result.tool_calls}, {"success"})

    def test_agent_concurrency_limit_is_respected(self):
        calls = [(f"c{index}", "check_database", {"latency_ms": 100}) for index in range(3)]
        _model, service = self.service([tool_reply(*calls), text_reply("Done.")], max_concurrent_calls=1)
        result = self.run_task(service)
        order = [entry["event"] for entry in result.trace if entry["event"] in ("tool_started", "tool_completed")]
        self.assertEqual(order, ["tool_started", "tool_completed"] * 3)

    def test_dependent_call_waits_for_its_source(self):
        _model, service = self.service([
            tool_reply(("read", "read_document", {"name": "quarterly-report"}),
                       ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
            lambda messages, tools: text_reply(str(last_tool_result(messages)["words"])),
        ])
        result = self.run_task(service)
        self.assertEqual([call["status"] for call in result.tool_calls], ["success", "success"])
        self.assertEqual(result.tool_calls[1]["depends_on"], ["read"])
        events = [(entry["event"], entry.get("call_id")) for entry in result.trace]
        self.assertLess(events.index(("tool_completed", "read")), events.index(("tool_started", "count")))
        self.assertEqual(result.final_response, "25")

    def test_failed_dependency_skips_the_dependent_call(self):
        _model, service = self.service([
            tool_reply(("read", "read_document", {"name": "missing"}),
                       ("count", "analyse_text", {"text": {"$ref": "read", "path": "text"}})),
            text_reply("Could not read it."),
        ])
        result = self.run_task(service)
        self.assertEqual([call["status"] for call in result.tool_calls], ["tool_error", "dependency_failed"])
        self.assertEqual(self.runtime_requests(), 1)

    def test_missing_result_field_is_an_invalid_dependency(self):
        _model, service = self.service([
            tool_reply(("read", "read_document", {"name": "incident-notes"}),
                       ("count", "analyse_text", {"text": {"$ref": "read", "path": "body"}})),
            text_reply("Done."),
        ])
        result = self.run_task(service)
        self.assertEqual(result.tool_calls[1]["status"], "invalid_dependency")
        self.assertEqual(self.runtime_requests(), 1)

    def test_simultaneous_tasks_stay_isolated(self):
        class MaximumModel(ModelAdapter):
            async def complete(self, messages, tools, model=None, on_text=None, timeout=None):
                if messages[-1].role == "tool":
                    return text_reply(str(json.loads(messages[-1].content)["maximum"]))
                values = [int(part) for part in messages[1].content.split()]
                return tool_reply(("c1", "check_database", {"latency_ms": 200}),
                                  ("c2", "dataset_maximum", {"values": values}))

        _model, service = self.service([], model=MaximumModel("max"))

        async def scenario():
            requests = [AgentRequest(" ".join(str(value) for value in range(index + 2))) for index in range(4)]
            return await asyncio.gather(*(service.run(request) for request in requests))

        began = time.monotonic()
        results = asyncio.run(scenario())
        self.assertLess(time.monotonic() - began, 0.8)
        self.assertEqual([result.final_response for result in results], ["1", "2", "3", "4"])
        self.assertEqual(len({result.task_id for result in results}), 4)
        self.assertEqual(self.runtime_requests(), 8)

    def test_task_limit_rejects_extra_tasks(self):
        _model, service = self.service([], model=ScriptedModel([text_reply("ok")] * 2, delay=0.3), max_tasks=1)

        async def scenario():
            first = asyncio.ensure_future(service.run(AgentRequest("one")))
            await asyncio.sleep(0.05)
            with self.assertRaises(AgentBusy):
                await service.run(AgentRequest("two"))
            return await first

        self.assertEqual(asyncio.run(scenario()).status, "completed")
        self.assertEqual(service.metrics.snapshot()["tasks"]["rejected"], 1)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        spec = ToolSpec("echo", "Echo.", {"type": "object"}, read_only=True)
        self.selector = ToolSelector([spec], AgentPolicy())

    def plan(self, *calls):
        return build_plan([ToolCallRequest(call_id, "echo", arguments) for call_id, arguments in calls], self.selector)

    def test_unknown_dependency_is_rejected(self):
        plan = self.plan(("a", {"x": {"$ref": "ghost"}}))
        self.assertEqual(plan[0].rejection.reason, "invalid_dependency")

    def test_cycles_are_rejected_but_independent_calls_survive(self):
        plan = self.plan(("a", {"x": {"$ref": "b"}}), ("b", {"x": {"$ref": "a"}}), ("c", {}),
                         ("d", {"x": {"$ref": "a"}}), ("e", {"x": {"$ref": "e"}}))
        self.assertEqual([call.rejection is None for call in plan], [False, False, True, False, False])

    def test_duplicate_call_ids_are_rejected(self):
        plan = self.plan(("a", {}), ("a", {}))
        self.assertIsNone(plan[0].rejection)
        self.assertEqual(plan[1].rejection.reason, "duplicate_call_id")

    def test_plain_objects_with_ref_like_keys_are_not_dependencies(self):
        plan = self.plan(("a", {}), ("b", {"x": {"$ref": "a", "other": 1}}))
        self.assertEqual(plan[1].depends_on, [])


class FlakyBackend(ToolBackend):
    def __init__(self, failures, status="rejected"):
        self.failures = failures
        self.status = status
        self.calls = 0

    def specs(self):
        return [ToolSpec("lookup", "Read data.", {"type": "object"}, read_only=True),
                ToolSpec("charge", "Charge a card.", {"type": "object"}),
                ToolSpec("upsert", "Write a record.", {"type": "object"}, idempotent=True)]

    async def invoke(self, spec, arguments, request_id, client_id, on_progress):
        self.calls += 1
        if self.calls <= self.failures:
            return ToolOutcome(self.status, error="busy")
        return ToolOutcome("success", {"ok": True})


class PolicyTests(AgentCase):
    def test_denied_tools_are_hidden_and_blocked(self):
        model, service = self.service([tool_reply(("c1", "read_document", {"name": "incident-notes"})),
                                       text_reply("Not allowed.")], denied_tools=frozenset({"read_document"}))
        result = self.run_task(service)
        self.assertNotIn("read_document", model.offered_tools[0])
        self.assertEqual(result.tool_calls[0]["status"], "not_permitted")
        self.assertEqual(self.runtime_requests(), 0)

    def test_missing_provider_usage_is_estimated(self):
        class NoUsage(ScriptedModel):
            async def complete(self, messages, tools, model=None, on_text=None, timeout=None):
                reply = await super().complete(messages, tools, model, on_text, timeout)
                reply.usage = None
                return reply

        model = NoUsage([tool_reply(("c1", "dataset_maximum", {"values": [1]})), text_reply("1")])
        _model, service = self.service([], model=model)
        result = self.run_task(service)
        self.assertEqual(result.status, "completed")
        self.assertGreater(result.usage.total, 0)
        responses = [entry for entry in result.trace if entry["event"] == "model_response"]
        self.assertTrue(all(entry["estimated"] for entry in responses))
        self.assertEqual(result.trace[0]["provider"], "scripted")

    def test_allowlist_hides_and_blocks_other_tools(self):
        model, service = self.service([tool_reply(("c1", "read_document", {"name": "incident-notes"})),
                                       text_reply("Not allowed.")], allowed_tools=frozenset({"dataset_average"}))
        result = self.run_task(service)
        self.assertEqual(model.offered_tools[0], ["dataset_average"])
        self.assertEqual(result.tool_calls[0]["status"], "not_permitted")
        self.assertEqual(self.runtime_requests(), 0)

    def test_write_tools_need_approval(self):
        save = tool_reply(("c1", "save_note", {"title": "t", "content": "c"}))
        _model, service = self.service([save, text_reply("Refused.")])
        self.assertEqual(self.run_task(service).tool_calls[0]["status"], "approval_denied")
        self.assertEqual(self.runtime_requests(), 0)
        _model, service = self.service([save, text_reply("Saved.")])
        result = self.run_task(service, approved_tools=["save_note"])
        self.assertEqual(result.tool_calls[0]["status"], "approval_denied")
        self.assertEqual(self.runtime_requests(), 0)

        async def approver(spec, arguments):
            return spec.name == "save_note"

        _model, service = self.service([save, text_reply("Saved.")])
        result = asyncio.run(service.run(AgentRequest("save", approved_tools=["save_note"]), approver))
        self.assertEqual(result.tool_calls[0]["status"], "success")

    def test_approval_callback_sees_the_validated_call(self):
        seen = []

        async def approver(spec, arguments):
            seen.append((spec.name, arguments))
            return False

        _model, service = self.service([tool_reply(("c1", "save_note", {"title": "t", "content": "c"})),
                                        text_reply("Refused.")])
        asyncio.run(service.run(AgentRequest("save"), approver))
        self.assertEqual(seen, [("save_note", {"title": "t", "content": "c"})])

    def test_tool_call_budget(self):
        calls = [(f"c{index}", "dataset_maximum", {"values": [index]}) for index in range(3)]
        model, service = self.service([tool_reply(*calls), text_reply("Partial.")], max_tool_calls=2)
        result = self.run_task(service)
        self.assertEqual([call["status"] for call in result.tool_calls].count("budget_exceeded"), 1)
        self.assertEqual(model.offered_tools[1], [])
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.final_response, "Partial.")
        self.assertEqual(self.runtime_requests(), 2)

    def test_token_budget(self):
        step = tool_reply(("c1", "dataset_maximum", {"values": [1]}))
        model, service = self.service([step, step, step, text_reply("x")], token_budget=20)
        result = self.run_task(service)
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(self.runtime_requests(), 1)
        self.assertTrue(any(entry["event"] == "budget_exceeded" for entry in result.trace))

    def test_transient_failures_of_safe_tools_are_retried(self):
        backend = FlakyBackend(failures=2)
        _model, service = self.service([tool_reply(("c1", "lookup", {})), text_reply("ok")], backends=[backend])
        result = self.run_task(service)
        self.assertEqual((result.tool_calls[0]["status"], result.tool_calls[0]["attempts"]), ("success", 3))
        self.assertEqual(service.metrics.snapshot()["tool_calls"]["retries"], 2)

    def test_unsafe_tools_are_never_retried(self):
        backend = FlakyBackend(failures=1)
        _model, service = self.service([tool_reply(("c1", "charge", {})), text_reply("failed")],
                                       backends=[backend], approval="none")
        result = self.run_task(service)
        self.assertEqual((result.tool_calls[0]["status"], backend.calls), ("rejected", 1))

    def test_idempotent_writes_may_be_retried(self):
        backend = FlakyBackend(failures=1)
        _model, service = self.service([tool_reply(("c1", "upsert", {})), text_reply("ok")],
                                       backends=[backend], approval="none")
        self.assertEqual(self.run_task(service).tool_calls[0]["attempts"], 2)

    def test_non_transient_failures_are_not_retried(self):
        policy = AgentPolicy(max_retries=5)
        spec = ToolSpec("lookup", "", {}, read_only=True)
        for status in ("tool_error", "timeout", "cancelled", "invalid_arguments"):
            self.assertFalse(policy.may_retry(spec, ToolOutcome(status), 1), status)
        self.assertTrue(policy.may_retry(spec, ToolOutcome("queue_timeout"), 5))
        self.assertFalse(policy.may_retry(spec, ToolOutcome("queue_timeout"), 6))

    def test_retries_stop_at_the_deadline(self):
        backend = FlakyBackend(failures=100)
        _model, service = self.service([tool_reply(("c1", "lookup", {})), text_reply("gave up")], backends=[backend],
                                       max_retries=100, retry_backoff=0.5, retry_backoff_limit=0.5, timeout=1.2)
        result = self.run_task(service)
        self.assertIn(result.status, ("completed", "timed_out"))
        self.assertLessEqual(backend.calls, 3)

    def test_budget_counts_only_executed_calls(self):
        budget = Budget(AgentPolicy(max_tool_calls=1))
        self.assertTrue(budget.take_tool_call())
        self.assertFalse(budget.take_tool_call())


if __name__ == "__main__":
    unittest.main()
