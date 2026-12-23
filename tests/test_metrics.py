"""Metrics stay consistent while many threads record into them."""

import threading
import unittest

from runtime.metrics import Metrics, summarise

DURATIONS = {"queue_wait": 0.001, "execution": 0.002, "total": 0.003}


class MetricsTests(unittest.TestCase):
    def test_percentiles(self):
        summary = summarise([float(value) for value in range(1, 101)])
        self.assertEqual((summary["p50"], summary["p95"], summary["p99"], summary["max"]), (51.0, 95.0, 99.0, 100.0))
        self.assertEqual(summarise([])["count"], 0)

    def test_concurrent_recording_gives_consistent_snapshots(self):
        metrics = Metrics()
        problems = []
        done = threading.Event()

        def record(index):
            tool = f"tool{index % 3}"
            for step in range(500):
                metrics.request_received(tool)
                metrics.execution_started()
                state = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")[step % 4]
                metrics.execution_finished()
                metrics.request_finished(tool, state, DURATIONS)

        def observe():
            while not done.is_set():
                snapshot = metrics.snapshot()
                requests = snapshot["requests"]
                finished = sum(requests[name] for name in ("completed", "failed", "cancelled", "timed_out"))
                if finished > requests["total"] or snapshot["active"]["executions"] < 0:
                    problems.append(snapshot)
                per_tool = sum(tool["total"] for tool in snapshot["tools"].values())
                if per_tool != requests["total"]:
                    problems.append(snapshot)

        observer = threading.Thread(target=observe)
        observer.start()
        writers = [threading.Thread(target=record, args=(index,)) for index in range(8)]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join()
        done.set()
        observer.join()
        self.assertEqual(problems, [])
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["requests"]["total"], 4000)
        self.assertEqual(snapshot["requests"]["completed"], 1000)
        self.assertEqual(snapshot["active"]["executions"], 0)
        self.assertEqual(sum(tool["timed_out"] for tool in snapshot["tools"].values()), 1000)

    def test_stream_buffer_peak_is_the_highest_seen(self):
        metrics = Metrics()
        metrics.stream_finished("completed", 10, 4)
        metrics.stream_finished("cancelled", 0, 2)
        streams = metrics.snapshot()["streams"]
        self.assertEqual((streams["buffer_peak"], streams["progress_coalesced"], streams["cancelled"]), (4, 10, 1))


if __name__ == "__main__":
    unittest.main()
