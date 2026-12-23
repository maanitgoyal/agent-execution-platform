"""run_call must leave no scheduler slot or lifecycle record behind when its caller is cancelled."""

import asyncio
import unittest

from runtime.async_calls import run_call
from runtime.protocol import ToolCall
from tests.helpers import make_config, make_runtime, wait_until


class RunCallCancellationTests(unittest.TestCase):
    def setUp(self):
        self.runtime = make_runtime(make_config(tool_set="agent", max_concurrent=1, thread_workers=1))

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def call(self, request_id, latency_ms):
        return ToolCall(request_id, self.runtime.tools.get("check_database"), {"latency_ms": latency_ms}, None)

    def settled(self):
        scheduler = self.runtime.scheduler.snapshot()
        return scheduler["waiting"] == 0 and scheduler["running"] == 0 and self.runtime.lifecycle.active_count() == 0

    def test_cancelling_a_queued_call_settles_it(self):
        async def scenario():
            first = asyncio.ensure_future(run_call(self.runtime, self.call("first", 300), "c"))
            await asyncio.sleep(0.05)
            second = asyncio.ensure_future(run_call(self.runtime, self.call("second", 10), "c"))
            await asyncio.sleep(0.05)
            self.assertEqual(self.runtime.scheduler.snapshot()["waiting"], 1)
            second.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await second
            return await first

        _execution, outcome = asyncio.run(scenario())
        self.assertEqual(outcome.kind, "success")
        self.assertTrue(wait_until(self.settled))
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["cancelled"], 1)

    def test_cancelling_before_start_releases_the_slot(self):
        async def scenario():
            task = asyncio.ensure_future(run_call(self.runtime, self.call("only", 300), "c"))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        self.assertTrue(wait_until(self.settled))
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["cancelled"], 1)

    def test_cancelling_a_running_call_stops_the_tool(self):
        async def scenario():
            task = asyncio.ensure_future(run_call(self.runtime, self.call("only", 5000), "c"))
            self.assertTrue(await asyncio.to_thread(wait_until, lambda: self.runtime.running_count() == 1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        self.assertTrue(wait_until(self.settled, timeout=3.0))
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["cancelled"], 1)


if __name__ == "__main__":
    unittest.main()
