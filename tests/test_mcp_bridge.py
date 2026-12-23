"""MCP interoperability: schema conversion everywhere, plus the official SDK client and server when installed."""

import asyncio
import os
import socket
import subprocess
import sys
import time
import unittest

from agent.model_adapter import ScriptedModel, text_reply, tool_reply
from agent.models import AgentRequest
from agent.policy import AgentPolicy
from agent.service import AgentService
from mcp_bridge.schema_adapter import mcp_result, mcp_tool_from_def, tool_spec_from_mcp, value_from_mcp_result
from tests.helpers import make_config, make_runtime, wait_until

try:
    import mcp_types as types
    from mcp import Client, StdioServerParameters
    from mcp.shared.exceptions import MCPError
    from mcp_bridge.client import McpToolBackend, parse_target
    from mcp_bridge.server_adapter import RuntimeMcpServer
    HAVE_SDK = True
except ImportError:
    HAVE_SDK = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_sdk = unittest.skipUnless(HAVE_SDK, "the official MCP SDK is not installed (pip install -r requirements-mcp.txt)")


class SchemaAdapterTests(unittest.TestCase):
    def setUp(self):
        self.runtime = make_runtime(make_config(tool_set="agent"))

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def test_registry_tools_become_mcp_tools(self):
        tool = mcp_tool_from_def(self.runtime.tools.get("save_note"))
        self.assertEqual(tool["name"], "save_note")
        self.assertIs(tool["inputSchema"], self.runtime.tools.get("save_note").input_schema)
        self.assertEqual(tool["annotations"], {"readOnlyHint": False, "destructiveHint": True,
                                               "idempotentHint": False, "openWorldHint": False})
        self.assertEqual(tool["_meta"], {"io.runtime/category": "blocking_io"})

    def test_remote_tools_are_prefixed_and_annotations_untrusted_by_default(self):
        remote = {"name": "lookup", "description": "Look up.", "inputSchema": {"type": "object"},
                  "annotations": {"readOnlyHint": True, "idempotentHint": True}}
        spec = tool_spec_from_mcp(remote, "crm")
        self.assertEqual((spec.name, spec.remote_name, spec.source), ("crm.lookup", "lookup", "crm"))
        self.assertEqual((spec.read_only, spec.idempotent), (False, False))
        trusted = tool_spec_from_mcp(remote, "crm", trust_annotations=True)
        self.assertEqual((trusted.read_only, trusted.idempotent), (True, True))
        broken = tool_spec_from_mcp({"name": "lookup", "description": 9, "inputSchema": "nope"}, "crm")
        self.assertEqual(broken.input_schema, {"type": "object"})
        self.assertEqual(broken.description, "lookup")

    def test_results_round_trip(self):
        success = mcp_result(True, {"total": 3})
        self.assertEqual(success["structuredContent"], {"total": 3})
        self.assertFalse(success["isError"])
        self.assertEqual(value_from_mcp_result(success), {"total": 3})
        self.assertEqual(value_from_mcp_result(mcp_result(True, [1, 2])), [1, 2])
        self.assertEqual(value_from_mcp_result(mcp_result(True, "plain words")), "plain words")
        failure = mcp_result(False, message="broken")
        self.assertEqual((failure["isError"], failure["content"][0]["text"]), (True, "broken"))


@needs_sdk
class SdkServerTests(unittest.TestCase):
    def setUp(self):
        self.runtime = make_runtime(make_config(tool_set="full"))
        self.server = RuntimeMcpServer(self.runtime, page_size=4).build()

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def with_client(self, scenario, mode="auto"):
        async def run():
            async with Client(self.server, mode=mode) as client:
                return await scenario(client)
        return asyncio.run(run())

    async def all_tools(self, client):
        names, cursor = [], None
        while True:
            page = await client.list_tools(cursor=cursor)
            names.extend(tool.name for tool in page.tools)
            cursor = page.next_cursor
            if cursor is None:
                return names

    def test_negotiates_current_and_legacy_protocols(self):
        async def check(client):
            return client.protocol_version, client.server_capabilities.tools is not None, client.server_info.name

        self.assertEqual(self.with_client(check), ("2026-07-28", True, "concurrent-tool-runtime"))
        version, has_tools, _name = self.with_client(check, mode="legacy")
        self.assertEqual((version, has_tools), ("2025-11-25", True))

    def test_tools_list_pages_through_the_whole_registry(self):
        self.assertEqual(self.with_client(self.all_tools), self.runtime.tools.names())

    def test_invalid_cursor_is_a_protocol_error(self):
        async def check(client):
            with self.assertRaises(MCPError) as caught:
                await client.list_tools(cursor="not-a-cursor")
            return caught.exception.code

        self.assertEqual(self.with_client(check), types.INVALID_PARAMS)

    def test_successful_call_returns_structured_content(self):
        async def check(client):
            await self.all_tools(client)
            return await client.call_tool("query_database", {"record_id": 3, "latency_ms": 5})

        result = self.with_client(check)
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_content["record_id"], 3)
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["completed"], 1)

    def test_tool_failures_and_bad_arguments_are_error_results(self):
        async def check(client):
            failed = await client.call_tool("simulate_failure", {})
            invalid = await client.call_tool("query_database", {"record_id": "seven"})
            return failed, invalid

        failed, invalid = self.with_client(check)
        self.assertTrue(failed.is_error)
        self.assertIn("simulated failure", failed.content[0].text)
        self.assertTrue(invalid.is_error)
        self.assertIn("record_id must be a finite number", invalid.content[0].text)
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["total"], 1)

    def test_unknown_tool_is_a_protocol_error(self):
        async def check(client):
            with self.assertRaises(MCPError) as caught:
                await client.call_tool("no_such_tool", {})
            return caught.exception.code

        self.assertEqual(self.with_client(check), types.INVALID_PARAMS)
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["total"], 0)

    def test_progress_notifications_reach_the_client(self):
        seen = []

        async def progress(done, total, message):
            seen.append((done, total))

        async def check(client):
            await self.all_tools(client)
            return await client.call_tool("process_file", {"stages": 4, "stage_delay_ms": 20},
                                          progress_callback=progress)

        self.assertFalse(self.with_client(check).is_error)
        self.assertEqual(seen[-1], (4.0, 4.0))
        self.assertEqual(seen, sorted(seen))

    def test_client_cancellation_cancels_the_runtime_call(self):
        async def check(client):
            call = asyncio.ensure_future(client.call_tool("simulate_timeout", {"seconds": 5}))
            await asyncio.to_thread(wait_until, lambda: self.runtime.running_count() == 1)
            call.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await call

        began = time.monotonic()
        self.with_client(check)
        self.assertTrue(wait_until(lambda: self.runtime.metrics_snapshot()["requests"]["cancelled"] == 1))
        self.assertLess(time.monotonic() - began, 3.0)


@needs_sdk
class McpBackendTests(unittest.TestCase):
    def setUp(self):
        self.remote = make_runtime(make_config(tool_set="agent"))
        self.backend = McpToolBackend("remote", RuntimeMcpServer(self.remote, page_size=3).build())

    def tearDown(self):
        self.backend.close()
        self.remote.shutdown(0.5)

    def test_discovers_every_page_with_prefixed_names(self):
        names = [spec.name for spec in self.backend.specs()]
        self.assertEqual(names, ["remote." + name for name in self.remote.tools.names()])
        self.assertTrue(all(not spec.read_only for spec in self.backend.specs()))
        self.assertEqual(self.backend.protocol_version, "2026-07-28")

    def test_agent_uses_remote_tools_through_the_backend(self):
        model = ScriptedModel([
            tool_reply(("c1", "remote.read_document", {"name": "incident-notes"}),
                       ("c2", "remote.analyse_text", {"text": {"$ref": "c1", "path": "text"}})),
            text_reply("done"),
        ])
        service = AgentService(model, [self.backend], AgentPolicy(approval="none"))
        result = asyncio.run(service.run(AgentRequest("summarise the incident")))
        self.assertEqual([call["status"] for call in result.tool_calls], ["success", "success"])
        self.assertIn('"sentences": 4', model.requests[1][-1].content)
        self.assertEqual(self.remote.metrics_snapshot()["requests"]["completed"], 2)

    def test_untrusted_remote_tools_need_approval(self):
        model = ScriptedModel([tool_reply(("c1", "remote.dataset_maximum", {"values": [1]})), text_reply("no")])
        service = AgentService(model, [self.backend], AgentPolicy())
        result = asyncio.run(service.run(AgentRequest("max")))
        self.assertEqual(result.tool_calls[0]["status"], "approval_denied")
        self.assertEqual(self.remote.metrics_snapshot()["requests"]["total"], 0)

    def test_agent_cancellation_reaches_the_remote_runtime(self):
        model = ScriptedModel([tool_reply(("c1", "remote.check_database", {"latency_ms": 4000}))])
        service = AgentService(model, [self.backend], AgentPolicy(approval="none"))
        request = AgentRequest("check")

        async def scenario():
            task = asyncio.ensure_future(service.run(request))
            await asyncio.to_thread(wait_until, lambda: self.remote.running_count() == 1)
            service.cancel(request.task_id)
            return await task

        self.assertEqual(asyncio.run(scenario()).status, "cancelled")
        self.assertTrue(wait_until(lambda: self.remote.metrics_snapshot()["requests"]["cancelled"] == 1))

    def test_discovery_can_be_refreshed(self):
        names = [spec.name for spec in self.backend.refresh()]
        self.assertEqual(names, [spec.name for spec in self.backend.specs()])
        self.assertTrue(all(spec.timeout == self.backend.call_timeout for spec in self.backend.specs()))

    def test_server_targets_are_parsed(self):
        self.assertEqual(parse_target("docs=http://127.0.0.1:9/mcp"), ("docs", "http://127.0.0.1:9/mcp"))
        name, target = parse_target("local=stdio:python mcp_server.py --tool-set agent")
        self.assertEqual((name, target.command, target.args), ("local", "python", ["mcp_server.py", "--tool-set", "agent"]))
        with self.assertRaises(ValueError):
            parse_target("missing-separator")


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

def server_command(*extra):
    return [sys.executable, "-B", os.path.join(ROOT, "mcp_server.py"), "--tool-set", "agent",
            "--process-workers", "1", *extra]


@needs_sdk
class McpProcessTests(unittest.TestCase):
    def test_stdio_server_process(self):
        command = server_command("--transport", "stdio")
        backend = McpToolBackend("local", StdioServerParameters(command=command[0], args=command[1:], cwd=ROOT))
        try:
            self.assertIn("local.dataset_average", [spec.name for spec in backend.specs()])
            spec = next(spec for spec in backend.specs() if spec.name == "local.dataset_average")
            outcome = asyncio.run(backend.invoke(spec, {"values": [2, 4]}, "r1", "c", lambda done, total: None))
            self.assertEqual((outcome.status, outcome.value), ("success", {"average": 3.0, "count": 2}))
        finally:
            backend.close()

    def test_http_server_process_and_disconnection(self):
        port = free_port()
        process = subprocess.Popen(server_command("--transport", "http", "--port", str(port)), cwd=ROOT,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        backend = None
        try:
            self.assertTrue(wait_until(lambda: port_open(port), timeout=30), "MCP HTTP server did not start")
            backend = McpToolBackend("web", f"http://127.0.0.1:{port}/mcp")
            spec = next(spec for spec in backend.specs() if spec.name == "web.dataset_maximum")
            outcome = asyncio.run(backend.invoke(spec, {"values": [3, 9]}, "r1", "c", lambda done, total: None))
            self.assertEqual(outcome.value, {"maximum": 9, "count": 2})
            process.kill()
            process.wait(10)
            began = time.monotonic()
            outcome = asyncio.run(backend.invoke(spec, {"values": [1]}, "r2", "c", lambda done, total: None))
            self.assertIn(outcome.status, ("connection", "protocol_error"))
            self.assertLess(time.monotonic() - began, 15)
        finally:
            if backend is not None:
                backend.close()
            if process.poll() is None:
                process.kill()
                process.wait(10)


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
