"""Cancellation, deadlines, backpressure and shutdown over real sockets for both servers."""

import json
import threading
import time
import unittest

from runtime.registry import ToolDef
from tests import process_tasks
from tests.helpers import Client, RunningServer, make_config, wait_until

TIMING = "io.runtime/timing"


def cancel_notice(request_id):
    return json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": request_id}}).encode()

def call_body(request_id, name, arguments, meta=None):
    params = {"name": name, "arguments": arguments}
    if meta:
        params["_meta"] = meta
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}).encode()

def states(runtime, tool):
    return [item["state"] for item in runtime.lifecycle.recent(200) if item["tool"] == tool]


class ReliabilityCase(unittest.TestCase):
    kind = "threaded"
    overrides = {}

    def setUp(self):
        config = make_config(stream_buffer=8, cancel_grace=0.3, **self.overrides)
        self.server = RunningServer(self.kind, config, warm=True)
        self.server.runtime.tools.register(ToolDef("ignore_stop", "", {"type": "object"}, "cpu", process_tasks.ignore_stop))
        self.server.start()
        self.runtime = self.server.runtime
        self.stopped = False

    def tearDown(self):
        if not self.stopped:
            self.server.stop()

    def client(self, client_id=None):
        connection = Client(self.server.port, headers={"X-Client-Id": client_id} if client_id else None)
        self.addCleanup(connection.close)
        return connection

    def in_background(self, function, *args):
        box = {}

        def run():
            try:
                box["value"] = function(*args)
            except Exception as problem:
                box["error"] = problem

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, box

    def assert_settled(self):
        self.assertTrue(wait_until(lambda: self.runtime.lifecycle.active_count() == 0, 10))
        self.assertTrue(wait_until(lambda: self.runtime.running_count() == 0, 5))
        self.assertEqual(self.runtime.scheduler.invariant_problems(), [])


class CancelBehaviour:
    def test_explicit_cancel_of_a_running_call(self):
        caller = self.client("alice")
        caller.send_body(call_body(7, "simulate_timeout", {"seconds": 30}))
        self.assertTrue(wait_until(lambda: self.runtime.running_count() == 1, 5))
        stranger = self.client("mallory")
        stranger.send_body(cancel_notice(7))
        self.assertEqual(stranger.read_response().status, 202)
        canceller = self.client("alice")
        canceller.send_body(cancel_notice(7))
        response = canceller.read_response()
        self.assertEqual((response.status, response.payload), (202, None))
        reply = caller.read_response()
        self.assertTrue(reply.final["result"]["isError"])
        self.assertEqual(reply.tool_text, "request cancelled")
        self.assertEqual(caller.rpc("server/discover", 8).status, 200)
        self.assert_settled()
        self.assertEqual(states(self.runtime, "simulate_timeout"), ["CANCELLED"])

    def test_explicit_cancel_of_a_stream_ends_it_with_a_final_event(self):
        caller = self.client("bob")
        caller.send("tools/call", {"name": "analyse_dataset", "arguments": {"batches": 200, "batch_delay_ms": 50}},
                    token="s1", request_id=3)
        head = caller.read_head()
        self.assertEqual(head.headers["content-type"], "text/event-stream")
        canceller = self.client("bob")
        canceller.send_body(cancel_notice(3))
        self.assertEqual(canceller.read_response().status, 202)
        response = self.read_rest_of_stream(caller)
        final = response[-1]
        self.assertTrue(final["result"]["isError"])
        self.assertEqual(final["result"]["content"][0]["text"], "request cancelled")
        self.assertEqual(caller.rpc("server/discover", 4).status, 200)
        self.assert_settled()
        self.assertEqual(self.runtime.metrics_snapshot()["streams"]["cancelled"], 1)

    def test_explicit_cancel_of_an_uncooperative_cpu_call_terminates_the_worker(self):
        caller = self.client("carol")
        caller.send_body(call_body(1, "ignore_stop", {"seconds": 60}))
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["busy"] == 1, 5))
        canceller = self.client("carol")
        canceller.send_body(cancel_notice(1))
        self.assertEqual(canceller.read_response().status, 202)
        self.assertEqual(caller.read_response().tool_text, "request cancelled")
        self.assert_settled()
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["workers_terminated"], 1)
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["workers"] == 2, 10))
        self.assertFalse(caller.call("hash_benchmark", {"iterations": 100}, request_id=2).final["result"]["isError"])

    def test_cancel_for_an_unknown_request_is_accepted_and_ignored(self):
        client = self.client("dave")
        client.send_body(cancel_notice(999))
        self.assertEqual(client.read_response().status, 202)
        self.assertEqual(client.rpc("server/discover", 1).status, 200)

    def test_timing_metadata_is_opt_in(self):
        client = self.client()
        client.send_body(call_body(1, "increment_counter", {}, {TIMING: True}))
        timing = client.read_response().final["result"]["_meta"][TIMING]
        self.assertGreaterEqual(timing["queue_ms"], 0)
        self.assertGreaterEqual(timing["run_ms"], 0)
        plain = client.call("increment_counter", {}, request_id=2)
        self.assertNotIn("_meta", plain.final["result"])

    def read_rest_of_stream(self, client):
        events = []
        pending = b""
        while True:
            size = int(client._take_line().split(b";")[0], 16)
            if size == 0:
                client._take_line()
                return events
            pending += client._take(size)
            client._take(2)
            while b"\n\n" in pending:
                raw, pending = pending.split(b"\n\n", 1)
                events.append(json.loads(raw[len(b"data: "):]))


class ResponsivenessBehaviour:
    def test_server_answers_quickly_while_cpu_work_runs(self):
        workers = [self.in_background(self.client(f"cpu{index}").call, "hash_benchmark", {"iterations": 3_000_000})
                   for index in range(2)]
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["busy"] == 2, 10))
        probe = self.client("probe")
        slowest = 0.0
        for request_id in range(20):
            started = time.monotonic()
            self.assertEqual(probe.rpc("server/discover", request_id).status, 200)
            slowest = max(slowest, time.monotonic() - started)
        self.assertGreater(self.runtime.executor.snapshot()["processes"]["busy"], 0)
        self.assertLess(slowest, 0.25)
        for thread, box in workers:
            thread.join(60)
            self.assertFalse(box["value"].final["result"]["isError"])

    def test_io_calls_complete_while_the_cpu_pool_is_saturated(self):
        workers = [self.in_background(self.client(f"cpu{index}").call, "ignore_stop", {"seconds": 3})
                   for index in range(2)]
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["busy"] == 2, 10))
        started = time.monotonic()
        response = self.client("io").call("query_database", {"record_id": 1, "latency_ms": 10})
        self.assertFalse(response.final["result"]["isError"])
        self.assertLess(time.monotonic() - started, 1.0)
        for thread, _box in workers:
            thread.join(30)


class BackpressureBehaviour:
    def test_producer_finishes_while_the_client_is_not_reading(self):
        client = self.client()
        client.send("tools/call", {"name": "simulate_slow_consumer", "arguments": {"events": 5000, "interval_ms": 0}},
                    token="flood")
        self.assertTrue(wait_until(lambda: "COMPLETED" in states(self.runtime, "simulate_slow_consumer"), 10))
        response = client.read_response()
        progress = [event["params"]["progress"] for event in response.progress]
        self.assertEqual(progress, sorted(set(progress)))
        self.assertEqual(progress[-1], 5000)
        self.assertEqual(json.loads(response.tool_text), {"events": 5000})
        self.assertTrue(wait_until(lambda: self.runtime.metrics_snapshot()["streams"]["completed"] == 1, 5))
        streams = self.runtime.metrics_snapshot()["streams"]
        self.assertLessEqual(streams["buffer_peak"], 8)
        self.assertGreater(streams["progress_coalesced"], 0)

    def test_disconnect_while_queued_frees_the_queue(self):
        blocker = self.client("holder")
        blocker.send_body(call_body(1, "exclusive_task", {"hold_ms": 3000}))
        self.assertTrue(wait_until(lambda: self.runtime.running_count() == 1, 5))
        waiting = Client(self.server.port, headers={"X-Client-Id": "waiter"})
        waiting.send_body(call_body(1, "simulate_timeout", {"seconds": 0}))
        self.assertTrue(wait_until(lambda: self.runtime.scheduler.snapshot()["waiting"] == 1, 5))
        waiting.close()
        self.assertTrue(wait_until(lambda: self.runtime.scheduler.snapshot()["waiting"] == 0, 5))
        self.assertTrue(wait_until(lambda: states(self.runtime, "simulate_timeout") == ["CANCELLED"], 5))
        self.assertEqual(blocker.read_response().tool_text, json.dumps({"held_ms": 3000}))
        self.assert_settled()


class ShutdownBehaviour:
    def test_shutdown_with_queued_running_streaming_and_cpu_work(self):
        streaming = self.client("s")
        streaming.send("tools/call", {"name": "analyse_dataset", "arguments": {"batches": 200, "batch_delay_ms": 50}},
                       token="st")
        streaming.read_head()
        computing = self.client("c")
        computing.send_body(call_body(1, "ignore_stop", {"seconds": 60}))
        self.assertTrue(wait_until(lambda: self.runtime.running_count() == 2, 10))
        queued = self.client("q")
        queued.send_body(call_body(1, "increment_counter", {}))
        self.assertTrue(wait_until(lambda: self.runtime.scheduler.snapshot()["waiting"] == 1, 5))
        stream_reader = self.in_background(CancelBehaviour.read_rest_of_stream, self, streaming)
        cpu_reader = self.in_background(computing.read_response)
        queued_reader = self.in_background(queued.read_response)
        started = time.monotonic()
        self.server.stop()
        self.stopped = True
        self.assertLess(time.monotonic() - started, 10)
        for thread, _box in (stream_reader, cpu_reader, queued_reader):
            thread.join(10)
        self.assertEqual(queued_reader[1]["value"].status, 503)
        self.assertEqual(cpu_reader[1]["value"].tool_text, "server is shutting down")
        final = stream_reader[1]["value"][-1]
        self.assertEqual(final["result"]["content"][0]["text"], "server is shutting down")
        self.assertTrue(wait_until(lambda: self.runtime.lifecycle.active_count() == 0, 5))
        self.assertTrue(all(item["state"] == "CANCELLED" for item in self.runtime.lifecycle.recent(10)))
        self.assertEqual(self.runtime.executor.snapshot()["processes"]["busy"], 0)


class ThreadedCancelTests(ReliabilityCase, CancelBehaviour):
    kind = "threaded"


class AsyncCancelTests(ReliabilityCase, CancelBehaviour):
    kind = "async"


class ThreadedResponsivenessTests(ReliabilityCase, ResponsivenessBehaviour):
    kind = "threaded"


class AsyncResponsivenessTests(ReliabilityCase, ResponsivenessBehaviour):
    kind = "async"


class ThreadedBackpressureTests(ReliabilityCase, BackpressureBehaviour):
    kind = "threaded"
    overrides = {"max_concurrent": 1}


class AsyncBackpressureTests(ReliabilityCase, BackpressureBehaviour):
    kind = "async"
    overrides = {"max_concurrent": 1}


class ThreadedShutdownTests(ReliabilityCase, ShutdownBehaviour):
    kind = "threaded"
    overrides = {"max_concurrent": 2}


class AsyncShutdownTests(ReliabilityCase, ShutdownBehaviour):
    kind = "async"
    overrides = {"max_concurrent": 2}


if __name__ == "__main__":
    unittest.main()
