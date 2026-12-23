"""Progress buffering, SSE streams, slow readers, disconnects and stream timeouts."""

import json
import threading
import time
import unittest

from runtime.lifecycle import RequestState
from runtime.streaming import ProgressChannel
from tests.helpers import Client, RunningServer, make_config, wait_until


class ProgressChannelTests(unittest.TestCase):
    def test_publish_never_blocks_and_keeps_the_newest_value(self):
        channel = ProgressChannel(capacity=4)
        started = time.monotonic()
        for done in range(1, 10001):
            channel.publish(done, 10000)
        self.assertLess(time.monotonic() - started, 1.0)
        items = channel.drain()
        self.assertEqual(len(items), 4)
        self.assertEqual(items[-1], (10000, 10000))
        self.assertEqual([done for done, _ in items], sorted(done for done, _ in items))
        self.assertEqual(channel.coalesced, 9996)

    def test_closed_channel_ignores_new_progress(self):
        channel = ProgressChannel(capacity=2)
        channel.publish(1)
        channel.close()
        channel.publish(2)
        self.assertEqual(channel.drain(), [(1, None)])

    def test_wait_wakes_on_publish_from_another_thread(self):
        channel = ProgressChannel(capacity=2)
        threading.Timer(0.05, channel.publish, args=(1, 2)).start()
        started = time.monotonic()
        channel.wait(5)
        self.assertLess(time.monotonic() - started, 1.0)


class StreamBehaviour:
    @classmethod
    def setUpClass(cls):
        cls.server = RunningServer(cls.kind, make_config(stream_buffer=8, execution_timeout=1.0)).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def client(self):
        connection = Client(self.server.port)
        self.addCleanup(connection.close)
        return connection

    def test_progress_then_final_result_then_reuse(self):
        client = self.client()
        response = client.call("analyse_readings", {"station_id": "AU01"}, token="p1")
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        progress = [event["params"]["progress"] for event in response.progress]
        self.assertEqual(progress, sorted(progress))
        self.assertTrue(all(event["params"]["progressToken"] == "p1" for event in response.progress))
        self.assertEqual(response.events[-1]["id"], 1)
        self.assertFalse(response.final["result"]["isError"])
        self.assertEqual(client.rpc("server/discover", 2).status, 200)

    def test_token_on_non_streaming_tool_returns_json(self):
        response = self.client().call("get_reading", {"station_id": "AU01"}, token="p2")
        self.assertIsNotNone(response.payload)

    def test_slow_reader_gets_bounded_progress_and_the_final_result(self):
        client = self.client()
        client.send("tools/call", {"name": "simulate_slow_consumer", "arguments": {"events": 3000, "interval_ms": 0}}, "slow")
        time.sleep(0.3)
        response = client.read_response(on_progress=lambda event: time.sleep(0.001))
        progress = [event["params"]["progress"] for event in response.progress]
        self.assertEqual(progress, sorted(set(progress)))
        self.assertLessEqual(len(progress), 3000)
        self.assertEqual(progress[-1], 3000)
        self.assertEqual(json.loads(response.tool_text), {"events": 3000})

    def test_disconnect_cancels_the_running_tool(self):
        client = Client(self.server.port)
        client.send("tools/call", {"name": "analyse_dataset", "arguments": {"batches": 200, "batch_delay_ms": 50}}, "gone")
        client.read_head()
        client.close()
        runtime = self.server.runtime
        self.assertTrue(wait_until(lambda: any(
            item["tool"] == "analyse_dataset" and item["state"] == "CANCELLED"
            for item in runtime.lifecycle.recent(50)
        ), 5))
        self.assertTrue(wait_until(lambda: runtime.running_count() == 0, 3))

    def test_stream_timeout_sends_an_error_result_last(self):
        response = self.client().call("simulate_slow_consumer", {"events": 1000, "interval_ms": 50}, token="late")
        self.assertTrue(response.final["result"]["isError"])
        self.assertEqual(response.tool_text, "execution timed out")
        self.assertGreater(len(response.progress), 0)
        self.assertNotIn("method", response.events[-1])


class ThreadedStreamTests(StreamBehaviour, unittest.TestCase):
    kind = "threaded"


class AsyncStreamTests(StreamBehaviour, unittest.TestCase):
    kind = "async"


if __name__ == "__main__":
    unittest.main()
