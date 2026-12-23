"""HTTP framing, error handling, limits, reuse and security for both servers."""

import json
import socket
import threading
import unittest

from tests.helpers import Client, RunningServer, make_config, wait_until


class ServerTestCase(unittest.TestCase):
    kind = "threaded"
    overrides = {}

    @classmethod
    def setUpClass(cls):
        cls.server = RunningServer(cls.kind, make_config(**cls.overrides)).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def client(self, **options):
        connection = Client(self.server.port, **options)
        self.addCleanup(connection.close)
        return connection

    def raw(self, data: bytes) -> Client:
        connection = self.client()
        connection.sock.sendall(data)
        return connection


class ProtocolBehaviour:
    def test_discover_list_and_reuse_one_connection(self):
        client = self.client()
        discover = client.rpc("server/discover", 1)
        listing = client.rpc("tools/list", 2)
        reading = client.call("get_reading", {"station_id": "AU01"}, request_id=3)
        self.assertEqual(discover.status, 200)
        self.assertIn("2026-07-28", discover.final["result"]["supportedVersions"])
        self.assertIn("query_database", [tool["name"] for tool in listing.final["result"]["tools"]])
        self.assertEqual(reading.final["id"], 3)
        self.assertFalse(reading.final["result"]["isError"])

    def test_many_concurrent_clients(self):
        results = []

        def worker(index):
            client = Client(self.server.port)
            try:
                response = client.call("query_database", {"record_id": index + 1, "latency_ms": 20}, request_id=index)
                results.append(json.loads(response.tool_text)["record_id"])
            finally:
                client.close()

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(30)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertEqual(sorted(results), list(range(1, 31)))

    def test_cpu_tool_over_the_network(self):
        response = self.client().call("calculate_primes", {"limit": 1000})
        self.assertEqual(json.loads(response.tool_text)["prime_count"], 168)

    def test_unknown_method_and_unknown_tool(self):
        client = self.client()
        method = client.rpc("tools/delete", 1)
        tool = client.call("missing_tool", {}, request_id=2)
        self.assertEqual((method.status, method.final["error"]["code"]), (404, -32601))
        self.assertEqual((tool.status, tool.final["error"]["code"]), (400, -32602))

    def test_invalid_arguments_are_a_tool_error(self):
        response = self.client().call("query_database", {"record_id": "seven"})
        self.assertEqual(response.status, 200)
        self.assertTrue(response.final["result"]["isError"])

    def test_invalid_json_keeps_the_connection_usable(self):
        client = self.client()
        client.send_body(b"{not json")
        broken = client.read_response()
        self.assertEqual((broken.status, broken.final["error"]["code"]), (400, -32700))
        self.assertEqual(client.rpc("server/discover").status, 200)

    def test_invalid_json_rpc_envelope(self):
        client = self.client()
        client.send_body(json.dumps({"id": 1, "method": "tools/list"}).encode())
        response = client.read_response()
        self.assertEqual((response.status, response.final["error"]["code"]), (400, -32600))

    def test_plugin_tool_is_available(self):
        response = self.client().call("echo_text", {"text": "hi"})
        self.assertEqual(json.loads(response.tool_text), {"echo": "hi"})


class FramingBehaviour:
    def assert_rejected(self, data: bytes, status: int):
        client = self.raw(data)
        response = client.read_head()
        self.assertEqual(response.status, status)
        self.assertEqual(response.headers.get("connection"), "close")
        self.assertTrue(client.closed_by_server())

    def test_malformed_request_line(self):
        self.assert_rejected(b"NONSENSE\r\n\r\n", 400)

    def test_wrong_method_and_path(self):
        self.assert_rejected(b"GET /mcp HTTP/1.1\r\nHost: x\r\n\r\n", 405)
        self.assert_rejected(b"POST /other HTTP/1.1\r\nContent-Length: 0\r\n\r\n", 404)

    def test_missing_or_conflicting_length(self):
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nHost: x\r\n\r\n", 400)
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}", 400)
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400)

    def test_chunked_request_bodies_are_refused(self):
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400)

    def test_body_too_large(self):
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nContent-Length: 2000000\r\n\r\n", 413)

    def test_headers_too_large(self):
        self.assert_rejected(b"POST /mcp HTTP/1.1\r\nX-Big: " + b"a" * 20000 + b"\r\n\r\n", 431)

    def test_request_split_across_many_writes(self):
        client = self.client()
        body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "server/discover", "params": {}}).encode()
        packet = b"POST /mcp HTTP/1.1\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        for byte in packet:
            client.sock.sendall(bytes([byte]))
        self.assertEqual(client.read_response().final["id"], 9)


class ThreadedProtocolTests(ServerTestCase, ProtocolBehaviour, FramingBehaviour):
    kind = "threaded"
    overrides = {"plugins": ["tools.example_plugin"]}


class AsyncProtocolTests(ServerTestCase, ProtocolBehaviour, FramingBehaviour):
    kind = "async"
    overrides = {"plugins": ["tools.example_plugin"]}


class LimitBehaviour:
    def test_idle_connection_is_closed(self):
        client = self.client()
        self.assertEqual(client.rpc("server/discover").status, 200)
        self.assertTrue(client.closed_by_server(timeout=3))

    def test_connection_limit(self):
        first = self.client()
        second = self.client()
        first.rpc("server/discover")
        second.rpc("server/discover")
        third = self.client()
        response = third.read_head()
        self.assertEqual(response.status, 503)
        self.assertTrue(third.closed_by_server())
        self.assertGreaterEqual(self.server.runtime.metrics_snapshot()["requests"]["connections_rejected"], 1)

    def test_full_queue_returns_503(self):
        blocker = self.client()
        blocker.send("tools/call", {"name": "simulate_timeout", "arguments": {"seconds": 0.5}})
        self.assertTrue(wait_until(lambda: self.server.runtime.scheduler.snapshot()["running"] == 1, 3))
        rejected = self.client()
        response = rejected.call("increment_counter", {})
        self.assertEqual((response.status, response.final["error"]["code"]), (503, -32000))
        self.assertFalse(blocker.read_response().final["result"]["isError"])


class ThreadedLimitTests(ServerTestCase, LimitBehaviour):
    kind = "threaded"
    overrides = {"idle_timeout": 0.5, "max_connections": 2, "max_concurrent": 1, "max_queue": 0}


class AsyncLimitTests(ServerTestCase, LimitBehaviour):
    kind = "async"
    overrides = {"idle_timeout": 0.5, "max_connections": 2, "max_concurrent": 1, "max_queue": 0}


class SecurityBehaviour:
    def test_missing_or_wrong_key_is_rejected_before_execution(self):
        client = self.client()
        missing = client.call("increment_counter", {}, request_id=1)
        wrong = client.call("increment_counter", {}, request_id=2, headers={"X-API-Key": "nope"})
        self.assertEqual((missing.status, missing.final["error"]["code"]), (401, -32001))
        self.assertEqual(wrong.status, 401)
        allowed = client.call("increment_counter", {}, request_id=3, headers={"X-API-Key": "s3cret-key"})
        self.assertEqual(json.loads(allowed.tool_text), {"value": 1})
        bearer = client.call("increment_counter", {}, request_id=4, headers={"Authorization": "Bearer s3cret-key"})
        self.assertEqual(json.loads(bearer.tool_text), {"value": 2})

    def test_metrics_never_contain_the_key_or_arguments(self):
        client = self.client(headers={"X-API-Key": "s3cret-key"})
        client.call("echo_text", {"text": "private-value"})
        metrics = client.call("get_server_metrics", {}, request_id=2)
        self.assertNotIn("s3cret-key", metrics.tool_text)
        self.assertNotIn("private-value", metrics.tool_text)
        self.assertNotIn("s3cret-key", repr(self.server.config))


class ThreadedSecurityTests(ServerTestCase, SecurityBehaviour):
    kind = "threaded"
    overrides = {"api_key": "s3cret-key", "plugins": ["tools.example_plugin"]}


class AsyncSecurityTests(ServerTestCase, SecurityBehaviour):
    kind = "async"
    overrides = {"api_key": "s3cret-key", "plugins": ["tools.example_plugin"]}


if __name__ == "__main__":
    unittest.main()
