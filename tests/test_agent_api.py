"""The agent HTTP API on both servers, with a deterministic fake model."""

import json
import os
import socket
import threading
import time
import unittest

from agent.execution_manager import LocalRuntimeBackend
from agent.model_adapter import ModelAdapter, text_reply, tool_reply
from agent.policy import AgentPolicy
from agent.service import AgentService
from tests.helpers import Client, RunningServer, make_config, wait_until


class RuleModel(ModelAdapter):
    async def complete(self, messages, tools, model=None, on_text=None, timeout=None):
        if messages[-1].role == "tool":
            reply = text_reply("result " + messages[-1].content)
        else:
            words = messages[1].content.split()
            if words[0] == "max":
                reply = tool_reply(("c1", "dataset_maximum", {"values": [int(word) for word in words[1:]]}))
            elif words[0] == "wait":
                reply = tool_reply(("c1", "check_database", {"latency_ms": int(words[1])}))
            elif words[0] == "save":
                reply = tool_reply(("c1", "save_note", {"title": "t", "content": "c"}))
            else:
                reply = text_reply("hello there")
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


def make_agent(runtime):
    service = AgentService(RuleModel("rules"), [LocalRuntimeBackend(runtime)], AgentPolicy(), max_tasks=4)
    service.attach(runtime)
    return service

def make_interactive_agent(runtime):
    service = AgentService(RuleModel("rules"), [LocalRuntimeBackend(runtime)],
                           AgentPolicy(approval_mode="interactive", approval_ttl=5), max_tasks=4)
    service.attach(runtime)
    return service

def send(client, method, path, payload=None, headers=None, raw=None):
    body = raw if raw is not None else (b"" if payload is None else json.dumps(payload).encode())
    lines = [f"{method} {path} HTTP/1.1", f"Host: 127.0.0.1:{client.port}"]
    lines += [f"{name}: {value}" for name, value in (headers or {}).items()]
    if method == "POST":
        lines.append(f"Content-Length: {len(body)}")
    client.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body)

def call(port, method, path, payload=None, headers=None, raw=None):
    client = Client(port)
    try:
        send(client, method, path, payload, headers, raw)
        return client.read_response()
    finally:
        client.close()


class AgentApiCases:
    kind = "threaded"
    config_overrides = {}

    def setUp(self):
        config = make_config(tool_set="agent", **self.config_overrides)
        self.server = RunningServer(self.kind, config, agent_factory=make_agent).start()
        self.port = self.server.port

    def tearDown(self):
        self.server.stop()

    def test_task_runs_and_returns_a_summary(self):
        response = call(self.port, "POST", "/agent/tasks", {"task": "max 3 9 4"})
        self.assertEqual(response.status, 200)
        summary = response.payload
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(summary["task_id"].startswith("agt_"))
        self.assertEqual(summary["final_response"], 'result {"maximum": 9, "count": 3}')
        self.assertEqual([entry["tool"] for entry in summary["tool_calls"]], ["dataset_maximum"])
        self.assertEqual(summary["iterations"], 2)
        self.assertIn("total_tokens", summary["usage"])

    def test_streaming_sends_progress_events_then_the_final_response(self):
        response = call(self.port, "POST", "/agent/tasks", {"task": "max 1 2", "stream": True})
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        kinds = [event["event"] for event in response.events]
        self.assertEqual(kinds[0], "task_started")
        for kind in ("model_request", "tool_selected", "tool_started", "tool_completed", "text_delta"):
            self.assertIn(kind, kinds)
        self.assertEqual(kinds[-1], "final_response")
        self.assertEqual(response.events[-1]["status"], "completed")
        self.assertFalse(any("arguments" in event for event in response.events))

    def test_accept_header_also_selects_streaming(self):
        response = call(self.port, "POST", "/agent/tasks", {"task": "hello"}, {"Accept": "text/event-stream"})
        self.assertEqual(response.events[-1]["final_response"], "hello there")

    def test_finished_tasks_can_be_looked_up(self):
        task_id = call(self.port, "POST", "/agent/tasks", {"task": "max 5"}).payload["task_id"]
        found = call(self.port, "GET", f"/agent/tasks/{task_id}")
        self.assertEqual((found.status, found.payload["status"]), (200, "completed"))
        events = [entry["event"] for entry in found.payload["trace"]]
        self.assertEqual((events[0], events[-1]), ("task_started", "final_response"))
        self.assertEqual(call(self.port, "GET", "/agent/tasks/agt_missing").status, 404)

    def test_running_task_can_be_cancelled_by_id(self):
        streaming = Client(self.port)
        try:
            send(streaming, "POST", "/agent/tasks", {"task": "wait 4000", "stream": True})
            streaming.read_head()
            agents = self.server.agent
            self.assertTrue(wait_until(lambda: agents.active_count() == 1))
            task_id = next(iter(agents._active))
            self.assertTrue(wait_until(lambda: self.server.runtime.running_count() == 1))
            cancelled = call(self.port, "POST", f"/agent/tasks/{task_id}/cancel")
            self.assertEqual(cancelled.status, 202)
            self.assertTrue(wait_until(lambda: agents.describe(task_id)["status"] == "cancelled"))
        finally:
            streaming.close()
        self.assertTrue(wait_until(lambda: self.server.runtime.metrics_snapshot()["requests"]["cancelled"] == 1))
        self.assertEqual(call(self.port, "POST", f"/agent/tasks/{task_id}/cancel").status, 404)

    def test_client_disconnect_cancels_the_task(self):
        client = Client(self.port)
        send(client, "POST", "/agent/tasks", {"task": "wait 4000"})
        self.assertTrue(wait_until(lambda: self.server.runtime.running_count() == 1))
        began = time.monotonic()
        client.sock.shutdown(socket.SHUT_RDWR)
        client.close()
        agents = self.server.agent
        self.assertTrue(wait_until(lambda: agents.metrics.snapshot()["tasks"]["cancelled"] == 1))
        self.assertLess(time.monotonic() - began, 3.0)

    def test_bad_requests_are_rejected(self):
        cases = [
            (None, b"{not json"),
            ({"task": ""}, None),
            ({"task": "x", "max_iterations": 0}, None),
            ({"task": "x", "unexpected": 1}, None),
            ({"task": "x", "approved_tools": "save_note"}, None),
            ({"task": "x", "stream": "yes"}, None),
        ]
        for payload, raw in cases:
            response = call(self.port, "POST", "/agent/tasks", payload, raw=raw)
            self.assertEqual(response.status, 400, payload or raw)
            self.assertIn("error", response.payload)

    def test_mcp_endpoint_still_works(self):
        client = Client(self.port)
        try:
            response = client.call("dataset_average", {"values": [2, 4]})
        finally:
            client.close()
        self.assertIn('"average": 3.0', response.tool_text)

    def test_agent_metrics_are_published(self):
        call(self.port, "POST", "/agent/tasks", {"task": "max 1"})
        client = Client(self.port)
        try:
            metrics = json.loads(client.call("get_server_metrics", {}).tool_text)
        finally:
            client.close()
        self.assertEqual(metrics["agents"]["tasks"]["completed"], 1)
        self.assertEqual(metrics["agents"]["tool_calls"]["succeeded"], 1)
        self.assertGreaterEqual(metrics["requests"]["completed"], 1)


class ThreadedAgentApiTests(AgentApiCases, unittest.TestCase):
    kind = "threaded"


class AsyncAgentApiTests(AgentApiCases, unittest.TestCase):
    kind = "async"


class AgentApiAuthTests(unittest.TestCase):
    def test_api_key_protects_agent_routes(self):
        for kind in ("threaded", "async"):
            server = RunningServer(kind, make_config(tool_set="agent", api_key="k3y"), agent_factory=make_agent).start()
            try:
                self.assertEqual(call(server.port, "POST", "/agent/tasks", {"task": "hello"}).status, 401)
                allowed = call(server.port, "POST", "/agent/tasks", {"task": "hello"}, {"Authorization": "Bearer k3y"})
                self.assertEqual(allowed.status, 200, kind)
            finally:
                server.stop()


class AgentApprovalApiTests(unittest.TestCase):
    def setUp(self):
        self.previous = os.environ.get("AGENT_APPROVER_KEY")
        os.environ["AGENT_APPROVER_KEY"] = "approve-me"
        self.server = RunningServer("threaded", make_config(tool_set="agent", agent_approval_mode="interactive"),
                                    agent_factory=make_interactive_agent).start()

    def tearDown(self):
        self.server.stop()
        if self.previous is None:
            os.environ.pop("AGENT_APPROVER_KEY", None)
        else:
            os.environ["AGENT_APPROVER_KEY"] = self.previous

    def test_required_mode_refuses_approval_endpoints(self):
        server = RunningServer("async", make_config(tool_set="agent"), agent_factory=make_agent).start()
        try:
            response = call(server.port, "GET", "/agent/approvals", headers={"X-Approver-Key": "approve-me"})
            self.assertEqual(response.status, 403)
        finally:
            server.stop()

    def test_requester_cannot_approve_with_the_api_key(self):
        self.assertEqual(call(self.server.port, "GET", "/agent/approvals").status, 401)
        self.assertEqual(call(self.server.port, "GET", "/agent/approvals",
                              headers={"Authorization": "Bearer k3y"}).status, 401)

    def test_approved_tools_do_not_authorise_a_write(self):
        server = RunningServer("threaded", make_config(tool_set="agent"), agent_factory=make_agent).start()
        try:
            response = call(server.port, "POST", "/agent/tasks",
                            {"task": "save", "approved_tools": ["save_note"]})
            self.assertEqual(response.status, 200)
            self.assertEqual(response.payload["tool_calls"][0]["status"], "approval_denied")
        finally:
            server.stop()

    def test_authorised_approver_can_approve_a_pending_write(self):
        outcome = {}

        def run():
            outcome["response"] = call(self.server.port, "POST", "/agent/tasks", {"task": "save"})

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(wait_until(lambda: self.server.agent.approvals.pending()))
        pending = call(self.server.port, "GET", "/agent/approvals", headers={"X-Approver-Key": "approve-me"})
        self.assertEqual(pending.status, 200)
        approval_id = pending.payload["approvals"][0]["approval_id"]
        found = call(self.server.port, "GET", f"/agent/approvals/{approval_id}",
                     headers={"X-Approver-Key": "approve-me"})
        self.assertEqual(found.payload["tool"], "save_note")
        decided = call(self.server.port, "POST", f"/agent/approvals/{approval_id}/approve",
                       headers={"X-Approver-Key": "approve-me"})
        self.assertEqual(decided.status, 200)
        duplicate = call(self.server.port, "POST", f"/agent/approvals/{approval_id}/approve",
                         headers={"X-Approver-Key": "approve-me"})
        self.assertEqual(duplicate.status, 409)
        worker.join(10)
        self.assertEqual(outcome["response"].payload["tool_calls"][0]["status"], "success")

    def test_rejected_approval_never_runs(self):
        outcome = {}

        def run():
            outcome["response"] = call(self.server.port, "POST", "/agent/tasks", {"task": "save"})

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(wait_until(lambda: self.server.agent.approvals.pending()))
        approval_id = self.server.agent.approvals.pending()[0]["approval_id"]
        rejected = call(self.server.port, "POST", f"/agent/approvals/{approval_id}/reject",
                        headers={"X-Approver-Key": "approve-me"})
        self.assertEqual(rejected.status, 200)
        worker.join(10)
        self.assertEqual(outcome["response"].payload["tool_calls"][0]["status"], "approval_denied")


class AgentDisabledTests(unittest.TestCase):
    def test_routes_do_not_exist_without_an_agent(self):
        for kind in ("threaded", "async"):
            server = RunningServer(kind, make_config()).start()
            try:
                self.assertEqual(call(server.port, "POST", "/agent/tasks", {"task": "hello"}).status, 404)
                self.assertEqual(call(server.port, "GET", "/agent/tasks/abc").status, 405)
            finally:
                server.stop()


if __name__ == "__main__":
    unittest.main()
