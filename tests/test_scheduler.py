"""Scheduler limits, ordering, queue handling and release behaviour."""

import random
import threading
import time
import unittest

from runtime.scheduler import QueueCancelled, QueueFull, Scheduler, SchedulerClosed


def granted(entry) -> bool:
    return entry.grant.done() and not entry.grant.cancelled() and entry.grant.exception() is None


class SchedulerLimitTests(unittest.TestCase):
    def test_global_limit_holds_extra_work_until_release(self):
        scheduler = Scheduler(max_concurrent=2, max_queue=10, max_per_client=5)
        first = scheduler.submit("1", "a", "tool", 10)
        second = scheduler.submit("2", "b", "tool", 10)
        third = scheduler.submit("3", "c", "tool", 10)
        self.assertTrue(granted(first) and granted(second))
        self.assertFalse(third.grant.done())
        scheduler.release(first)
        self.assertTrue(granted(third))
        self.assertEqual(scheduler.snapshot()["running"], 2)

    def test_per_client_limit_lets_other_clients_go_first(self):
        scheduler = Scheduler(max_concurrent=4, max_queue=10, max_per_client=1)
        first = scheduler.submit("1", "a", "tool", 10)
        second = scheduler.submit("2", "a", "tool", 10)
        other = scheduler.submit("3", "b", "tool", 10)
        self.assertTrue(granted(first))
        self.assertFalse(second.grant.done())
        self.assertTrue(granted(other))
        scheduler.release(first)
        self.assertTrue(granted(second))

    def test_per_tool_limit(self):
        scheduler = Scheduler(max_concurrent=4, max_queue=10, max_per_client=4)
        first = scheduler.submit("1", "a", "slow", 1)
        second = scheduler.submit("2", "b", "slow", 1)
        different = scheduler.submit("3", "c", "fast", 1)
        self.assertTrue(granted(first) and granted(different))
        self.assertFalse(second.grant.done())
        scheduler.release(first)
        self.assertTrue(granted(second))

    def test_queue_full_is_rejected_without_leaking_state(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=1, max_per_client=5)
        scheduler.submit("1", "a", "tool", 10)
        scheduler.submit("2", "b", "tool", 10)
        with self.assertRaises(QueueFull):
            scheduler.submit("3", "c", "tool", 10)
        snapshot = scheduler.snapshot()
        self.assertEqual(snapshot["waiting"], 1)
        self.assertEqual(snapshot["running"], 1)

    def test_zero_queue_still_admits_work_that_can_run_now(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=0, max_per_client=5)
        first = scheduler.submit("1", "a", "tool", 10)
        self.assertTrue(granted(first))
        with self.assertRaises(QueueFull):
            scheduler.submit("2", "a", "tool", 10)


class SchedulerOrderTests(unittest.TestCase):
    def run_order(self, policy: str):
        scheduler = Scheduler(max_concurrent=1, max_queue=10, max_per_client=5, policy=policy)
        blocker = scheduler.submit("blocker", "z", "tool", 10)
        entries = [
            scheduler.submit("a1", "a", "tool", 10),
            scheduler.submit("a2", "a", "tool", 10),
            scheduler.submit("a3", "a", "tool", 10),
            scheduler.submit("b1", "b", "tool", 10),
            scheduler.submit("c1", "c", "tool", 10),
        ]
        order = []
        current = blocker
        for _ in entries:
            scheduler.release(current)
            current = next(entry for entry in entries if granted(entry) and entry.request_id not in order)
            order.append(current.request_id)
        return order

    def test_fifo_grants_in_arrival_order(self):
        self.assertEqual(self.run_order("fifo"), ["a1", "a2", "a3", "b1", "c1"])

    def test_round_robin_alternates_between_clients(self):
        self.assertEqual(self.run_order("round_robin"), ["a1", "b1", "c1", "a2", "a3"])

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            Scheduler(1, 1, 1, policy="random")


class SchedulerReleaseTests(unittest.TestCase):
    def test_withdraw_cancels_a_queued_entry(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=5, max_per_client=5)
        running = scheduler.submit("1", "a", "tool", 10)
        queued = scheduler.submit("2", "b", "tool", 10)
        self.assertTrue(scheduler.withdraw(queued, QueueCancelled("cancelled")))
        self.assertIsInstance(queued.grant.exception(), QueueCancelled)
        self.assertFalse(scheduler.withdraw(running, QueueCancelled("cancelled")))
        self.assertEqual(scheduler.snapshot()["waiting"], 0)

    def test_release_is_idempotent(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=5, max_per_client=5)
        first = scheduler.submit("1", "a", "tool", 10)
        second = scheduler.submit("2", "b", "tool", 10)
        third = scheduler.submit("3", "c", "tool", 10)
        scheduler.release(first)
        scheduler.release(first)
        self.assertTrue(granted(second))
        self.assertFalse(third.grant.done())
        self.assertEqual(scheduler.snapshot()["running"], 1)

    def test_close_rejects_waiting_and_new_work(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=5, max_per_client=5)
        scheduler.submit("1", "a", "tool", 10)
        queued = scheduler.submit("2", "b", "tool", 10)
        scheduler.close()
        self.assertIsInstance(queued.grant.exception(), SchedulerClosed)
        with self.assertRaises(SchedulerClosed):
            scheduler.submit("3", "c", "tool", 10)

    def test_many_threads_never_exceed_limits_or_deadlock(self):
        scheduler = Scheduler(max_concurrent=4, max_queue=1000, max_per_client=2, policy="round_robin")
        lock = threading.Lock()
        active = {"total": 0, "peak": 0}
        per_client_peak = {}
        failures = []

        def worker(client: str) -> None:
            rng = random.Random(client)
            for index in range(40):
                entry = scheduler.submit(f"{client}-{index}", client, "tool", 3)
                try:
                    entry.grant.result(timeout=10)
                except Exception as problem:
                    failures.append(problem)
                    return
                with lock:
                    active["total"] += 1
                    active["peak"] = max(active["peak"], active["total"])
                    per_client_peak[client] = per_client_peak.get(client, 0) + 1
                    if per_client_peak[client] > 2:
                        failures.append(AssertionError("per-client limit exceeded"))
                time.sleep(rng.random() / 2000)
                with lock:
                    active["total"] -= 1
                    per_client_peak[client] -= 1
                scheduler.release(entry)

        threads = [threading.Thread(target=worker, args=(f"client-{n % 5}",)) for n in range(15)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertFalse(any(thread.is_alive() for thread in threads), "scheduler deadlocked")
        self.assertEqual(failures, [])
        self.assertLessEqual(active["peak"], 3)
        snapshot = scheduler.snapshot()
        self.assertEqual((snapshot["running"], snapshot["waiting"]), (0, 0))
        self.assertEqual(scheduler.invariant_problems(), [])


class SchedulerPoolAndAccountingTests(unittest.TestCase):
    def test_pool_limit_caps_cpu_work_without_blocking_other_work(self):
        scheduler = Scheduler(max_concurrent=8, max_queue=10, max_per_client=8, pool_limits={"cpu": 2})
        cpu = [scheduler.submit(str(index), f"c{index}", f"cpu{index}", 4, "cpu") for index in range(3)]
        io = scheduler.submit("io", "x", "io", 4)
        self.assertEqual([granted(entry) for entry in cpu], [True, True, False])
        self.assertTrue(granted(io))
        self.assertEqual(scheduler.snapshot()["running_by_pool"], {"cpu": 2})
        scheduler.release(cpu[0])
        self.assertTrue(granted(cpu[2]))
        self.assertEqual(scheduler.invariant_problems(), [])

    def test_snapshot_hides_client_ids_and_tracks_peaks_and_rejections(self):
        scheduler = Scheduler(max_concurrent=1, max_queue=1, max_per_client=1)
        first = scheduler.submit("1", "private-client", "tool", 5)
        scheduler.submit("2", "other", "tool", 5)
        with self.assertRaises(QueueFull):
            scheduler.submit("3", "third", "tool", 5)
        snapshot = scheduler.snapshot()
        self.assertNotIn("private-client", repr(snapshot))
        self.assertEqual(len(snapshot["running_by_client"]), 1)
        self.assertEqual((snapshot["peak_waiting"], snapshot["rejected_queue_full"]), (1, 1))
        scheduler.release(first)
        self.assertEqual(scheduler.snapshot()["peak_running"], 1)

    def test_release_withdraw_and_close_racing_keep_counters_valid(self):
        scheduler = Scheduler(max_concurrent=3, max_queue=500, max_per_client=2, pool_limits={"cpu": 1})
        problems = []
        done = threading.Event()

        def check():
            while not done.is_set():
                problems.extend(scheduler.invariant_problems())

        def worker(client):
            rng = random.Random(client)
            for index in range(60):
                pool = "cpu" if rng.random() < 0.3 else None
                try:
                    entry = scheduler.submit(f"{client}-{index}", client, rng.choice(["a", "b"]), 2, pool)
                except (QueueFull, SchedulerClosed):
                    continue
                if rng.random() < 0.3:
                    scheduler.withdraw(entry, QueueCancelled("cancelled") if rng.random() < 0.5 else None)
                try:
                    entry.grant.result(timeout=10)
                except Exception:
                    continue
                scheduler.release(entry)
                scheduler.release(entry)

        checker = threading.Thread(target=check)
        checker.start()
        threads = [threading.Thread(target=worker, args=(f"client-{n % 4}",)) for n in range(12)]
        for thread in threads:
            thread.start()
        threading.Timer(0.05, scheduler.close).start()
        for thread in threads:
            thread.join(30)
        done.set()
        checker.join()
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(problems, [])
        self.assertEqual(scheduler.snapshot()["running"], 0)


if __name__ == "__main__":
    unittest.main()
