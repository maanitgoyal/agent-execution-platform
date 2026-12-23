"""The integrated pipeline: admission, scheduling, execution, deadlines, cancellation and shutdown."""

import random
import threading
import time
import unittest

from runtime.engine import Rejected
from runtime.lifecycle import RequestState
from runtime.protocol import ToolCall
from runtime.registry import ToolDef
from tests import process_tasks
from tests.helpers import make_config, make_runtime, wait_until


def ignore(done, total=None):
    return None

def stubborn_sleep(arguments, context):
    time.sleep(arguments["seconds"])
    return {"slept": arguments["seconds"]}

def report_remaining(arguments, context):
    return {"remaining": context.remaining()}


class RuntimeTestCase(unittest.TestCase):
    config_overrides = {}
    warm = False

    def setUp(self):
        self.runtime = make_runtime(make_config(**self.config_overrides), self.warm)
        self.runtime.tools.register(ToolDef("stubborn_sleep", "", {"type": "object"}, "blocking_io", stubborn_sleep))
        self.runtime.tools.register(ToolDef("report_remaining", "", {"type": "object"}, "blocking_io", report_remaining))
        self.runtime.tools.register(ToolDef("ignore_stop", "", {"type": "object"}, "cpu", process_tasks.ignore_stop))

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def call(self, name, arguments, request_id=1):
        return ToolCall(request_id, self.runtime.tools.get(name), arguments, None)

    def run_call(self, name, arguments, client="client"):
        execution = self.runtime.admit(self.call(name, arguments), client)
        outcome = self.runtime.wait_for_grant(execution)
        if outcome is None:
            outcome = self.runtime.start(execution, ignore)
        if outcome is None:
            outcome = self.runtime.wait_for_result(execution)
        return execution, outcome

    def start_in_background(self, name, arguments, client="client", request_id=1):
        execution = self.runtime.admit(self.call(name, arguments, request_id), client)
        self.assertIsNone(self.runtime.wait_for_grant(execution))
        self.assertIsNone(self.runtime.start(execution, ignore))
        return execution

    def assert_idle(self):
        self.assertTrue(wait_until(lambda: self.runtime.scheduler.snapshot()["running"] == 0, 5))
        self.assertTrue(wait_until(lambda: self.runtime.metrics.gauge("executions") == 0, 5))
        self.assertEqual(self.runtime.scheduler.invariant_problems(), [])
        self.assertEqual(self.runtime.running_count(), 0)


class OutcomeTests(RuntimeTestCase):
    def test_success_releases_the_slot_and_records_metrics(self):
        execution, outcome = self.run_call("query_database", {"record_id": 5, "latency_ms": 1})
        self.assertEqual(outcome.kind, "success")
        self.assertEqual(outcome.value["record_id"], 5)
        self.assertIs(execution.record.state, RequestState.COMPLETED)
        self.assert_idle()
        snapshot = self.runtime.metrics_snapshot()
        self.assertEqual(snapshot["requests"]["completed"], 1)
        tool = snapshot["tools"]["query_database"]
        self.assertEqual((tool["total"], tool["completed"]), (1, 1))
        self.assertEqual(tool["execution_seconds"]["count"], 1)

    def test_tool_failure_is_reported_and_releases_resources(self):
        execution, outcome = self.run_call("simulate_failure", {})
        self.assertEqual((outcome.kind, outcome.message), ("tool_error", "simulated failure"))
        self.assertIs(execution.record.state, RequestState.FAILED)
        self.assert_idle()
        self.assertEqual(self.runtime.metrics_snapshot()["tools"]["simulate_failure"]["failed"], 1)

    def test_async_tool_runs_through_the_pipeline(self):
        _, outcome = self.run_call("fetch_remote_data", {"delay_ms": 5})
        self.assertEqual(outcome.kind, "success")

    def test_completed_request_cannot_be_cancelled(self):
        execution, _ = self.run_call("increment_counter", {})
        self.assertFalse(self.runtime.cancel(execution))
        self.assertIs(execution.record.state, RequestState.COMPLETED)

    def test_job_status_and_metrics_tools_see_the_runtime(self):
        execution, _ = self.run_call("increment_counter", {"amount": 2})
        _, status = self.run_call("get_job_status", {"job_id": execution.record.request_id})
        self.assertEqual(status.value["state"], "COMPLETED")
        _, metrics = self.run_call("get_server_metrics", {})
        self.assertGreaterEqual(metrics.value["requests"]["completed"], 2)

    def test_metrics_never_contain_client_ids_or_arguments(self):
        self.run_call("query_database", {"record_id": 424242, "latency_ms": 1}, client="secret-client-name")
        text = repr(self.runtime.metrics_snapshot())
        self.assertNotIn("secret-client-name", text)
        self.assertNotIn("424242", text)


class TimeoutTests(RuntimeTestCase):
    config_overrides = {"execution_timeout": 0.3}

    def test_cooperative_tool_is_timed_out_and_stops(self):
        started = time.monotonic()
        execution, outcome = self.run_call("simulate_timeout", {"seconds": 30})
        self.assertEqual(outcome.kind, "timeout")
        self.assertLess(time.monotonic() - started, 2)
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 3))
        self.assertIs(execution.record.state, RequestState.TIMED_OUT)
        self.assert_idle()
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["timed_out"], 1)

    def test_uncooperative_thread_keeps_its_slot_until_it_really_finishes(self):
        started = time.monotonic()
        execution, outcome = self.run_call("stubborn_sleep", {"seconds": 1.0})
        self.assertEqual(outcome.kind, "timeout")
        self.assertLess(time.monotonic() - started, 0.9)
        self.assertIs(execution.record.state, RequestState.RUNNING)
        self.assertEqual(execution.record.describe()["stopping"], "timed_out")
        self.assertEqual(self.runtime.scheduler.snapshot()["running"], 1)
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["timed_out"], 0)
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 3))
        self.assertIs(execution.record.state, RequestState.TIMED_OUT)
        self.assert_idle()

    def test_tool_context_deadline_reflects_the_execution_limit(self):
        _, outcome = self.run_call("report_remaining", {})
        self.assertGreater(outcome.value["remaining"], 0)
        self.assertLessEqual(outcome.value["remaining"], 0.31)


class DeadlineTests(RuntimeTestCase):
    config_overrides = {"request_timeout": 0.3}

    def test_overall_deadline_caps_the_tool_limit(self):
        execution, outcome = self.run_call("simulate_timeout", {"seconds": 1.5})
        self.assertEqual(outcome.kind, "timeout")
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 3))
        self.assertLess(execution.record.durations()["total"], 1.0)

    def test_request_never_starts_after_its_overall_deadline(self):
        execution = self.runtime.admit(self.call("increment_counter", {}), "client")
        self.assertIsNone(self.runtime.wait_for_grant(execution))
        time.sleep(0.35)
        outcome = self.runtime.start(execution, ignore)
        self.assertEqual(outcome.kind, "timeout")
        self.assertIsNone(execution.record.started_at)
        self.assertIs(execution.record.state, RequestState.TIMED_OUT)
        self.assert_idle()


class QueueDeadlineTests(RuntimeTestCase):
    config_overrides = {"max_concurrent": 1, "request_timeout": 0.3, "queue_timeout": 10}

    def test_overall_deadline_expires_a_queued_request(self):
        blocker = self.start_in_background("simulate_timeout", {"seconds": 5})
        execution, outcome = self.run_call("increment_counter", {}, client="other")
        self.assertEqual(outcome.kind, "queue_timeout")
        self.assertIn("deadline", outcome.message)
        self.assertIsNone(execution.record.started_at)
        self.runtime.cancel(blocker)
        self.assert_idle()


class QueueTests(RuntimeTestCase):
    config_overrides = {"max_concurrent": 1, "max_queue": 1, "queue_timeout": 0.2}

    def test_queue_wait_timeout(self):
        blocker = self.start_in_background("simulate_timeout", {"seconds": 1.5})
        execution, outcome = self.run_call("increment_counter", {}, client="other")
        self.assertEqual(outcome.kind, "queue_timeout")
        self.assertIs(execution.record.state, RequestState.TIMED_OUT)
        self.assertEqual(self.runtime.scheduler.snapshot()["waiting"], 0)
        self.runtime.cancel(blocker)
        self.assert_idle()

    def test_queue_full_is_rejected(self):
        blocker = self.start_in_background("simulate_timeout", {"seconds": 1.5})
        queued = self.runtime.admit(self.call("increment_counter", {}), "other")
        with self.assertRaises(Rejected):
            self.runtime.admit(self.call("increment_counter", {}), "third")
        snapshot = self.runtime.metrics_snapshot()
        self.assertEqual(snapshot["requests"]["rejected"], 1)
        self.assertEqual(snapshot["scheduler"]["rejected_queue_full"], 1)
        self.runtime.cancel(blocker)
        self.assertIsNone(self.runtime.wait_for_grant(queued))
        self.assertIsNone(self.runtime.start(queued, ignore))
        self.assertEqual(self.runtime.wait_for_result(queued).kind, "success")


class ToolQueueTimeoutTests(RuntimeTestCase):
    def test_tool_specific_queue_timeout_applies(self):
        holder = self.start_in_background("exclusive_task", {"hold_ms": 2000})
        started = time.monotonic()
        _, outcome = self.run_call("exclusive_task", {"hold_ms": 1}, client="other")
        self.assertEqual(outcome.kind, "queue_timeout")
        self.assertLess(time.monotonic() - started, 1.0)
        self.runtime.cancel(holder)
        self.assert_idle()


class CancellationTests(RuntimeTestCase):
    config_overrides = {"max_concurrent": 1}

    def test_queued_request_is_removed_and_marked_cancelled(self):
        blocker = self.start_in_background("simulate_timeout", {"seconds": 1.5})
        queued = self.runtime.admit(self.call("increment_counter", {}), "other")
        self.assertTrue(self.runtime.cancel(queued))
        self.assertFalse(self.runtime.cancel(queued))
        self.assertEqual(self.runtime.scheduler.snapshot()["waiting"], 0)
        outcome = self.runtime.wait_for_grant(queued)
        self.assertEqual(outcome.kind, "cancelled")
        self.assertIs(queued.record.state, RequestState.CANCELLED)
        self.assertIsNone(queued.record.started_at)
        self.assertIs(blocker.record.state, RequestState.RUNNING)
        self.runtime.cancel(blocker)
        self.assert_idle()

    def test_disconnect_while_queued_gives_no_reply(self):
        blocker = self.start_in_background("simulate_timeout", {"seconds": 1.5})
        queued = self.runtime.admit(self.call("increment_counter", {}), "other")
        self.runtime.cancel(queued, "disconnected")
        self.assertEqual(self.runtime.wait_for_grant(queued).kind, "abandoned")
        self.assertIs(queued.record.state, RequestState.CANCELLED)
        self.runtime.cancel(blocker)
        self.assert_idle()

    def test_cancel_between_grant_and_start_never_runs_the_tool(self):
        execution = self.runtime.admit(self.call("increment_counter", {}), "client")
        self.assertIsNone(self.runtime.wait_for_grant(execution))
        self.assertTrue(self.runtime.cancel(execution))
        outcome = self.runtime.start(execution, ignore)
        self.assertEqual(outcome.kind, "cancelled")
        self.assertIsNone(execution.future)
        self.assertIs(execution.record.state, RequestState.CANCELLED)
        self.assert_idle()

    def test_running_thread_tool_stops_when_cancelled(self):
        execution = self.start_in_background("analyse_dataset", {"batches": 100, "batch_delay_ms": 200})
        self.assertTrue(wait_until(lambda: execution.future.running(), 2))
        started = time.monotonic()
        self.assertTrue(self.runtime.cancel(execution))
        outcome = self.runtime.wait_for_result(execution)
        self.assertEqual(outcome.kind, "cancelled")
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 2))
        self.assertIs(execution.record.state, RequestState.CANCELLED)
        self.assert_idle()

    def test_explicit_cancel_by_client_and_request_id(self):
        execution = self.start_in_background("simulate_timeout", {"seconds": 5}, client="alice", request_id=42)
        self.assertFalse(self.runtime.cancel_by_client("bob", 42))
        self.assertFalse(self.runtime.cancel_by_client("alice", 41))
        self.assertTrue(self.runtime.cancel_by_client("alice", 42))
        self.assertEqual(self.runtime.wait_for_result(execution).kind, "cancelled")
        self.assertTrue(wait_until(lambda: execution.record.state is RequestState.CANCELLED, 2))
        self.assertFalse(self.runtime.cancel_by_client("alice", 42))

    def test_cancel_racing_with_completion_leaves_one_final_state(self):
        for _ in range(30):
            execution = self.start_in_background("increment_counter", {})
            racer = threading.Thread(target=self.runtime.cancel, args=(execution,))
            racer.start()
            self.runtime.wait_for_result(execution)
            racer.join()
            self.assertTrue(wait_until(lambda: execution.record.is_terminal, 2))
            self.assertIn(execution.record.state, (RequestState.COMPLETED, RequestState.CANCELLED))
        self.assert_idle()
        requests = self.runtime.metrics_snapshot()["requests"]
        self.assertEqual(requests["completed"] + requests["cancelled"], 30)

    def test_cancel_after_completion_is_ignored(self):
        execution = self.start_in_background("increment_counter", {})
        self.assertTrue(wait_until(lambda: execution.future.done(), 2))
        self.assertFalse(self.runtime.cancel(execution))
        self.assertIs(execution.record.state, RequestState.COMPLETED)


class ProcessCancellationTests(RuntimeTestCase):
    config_overrides = {"cancel_grace": 0.3}
    warm = True

    def test_cooperative_process_tool_stops_when_cancelled(self):
        execution = self.start_in_background("hash_benchmark", {"iterations": 5_000_000})
        self.assertTrue(wait_until(lambda: execution.future.running(), 5))
        started = time.monotonic()
        self.runtime.cancel(execution)
        outcome = self.runtime.wait_for_result(execution)
        self.assertEqual(outcome.kind, "cancelled")
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 3))
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertIs(execution.record.state, RequestState.CANCELLED)
        self.assert_idle()
        self.assertEqual(self.runtime.metrics_snapshot()["requests"]["workers_terminated"], 0)

    def test_uncooperative_process_tool_is_terminated_after_the_grace_period(self):
        execution = self.start_in_background("ignore_stop", {"seconds": 60})
        self.assertTrue(wait_until(lambda: execution.future.running(), 5))
        self.runtime.cancel(execution)
        self.assertEqual(self.runtime.wait_for_result(execution).kind, "cancelled")
        self.assertIs(execution.record.state, RequestState.RUNNING)
        self.assertEqual(self.runtime.scheduler.snapshot()["running_by_pool"], {"cpu": 1})
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 5))
        self.assertIs(execution.record.state, RequestState.CANCELLED)
        self.assertIn("terminated", execution.record.error)
        self.assert_idle()
        snapshot = self.runtime.metrics_snapshot()
        self.assertEqual(snapshot["requests"]["workers_terminated"], 1)
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["workers"] == 2, 10))
        _, outcome = self.run_call("hash_benchmark", {"iterations": 100})
        self.assertEqual(outcome.kind, "success")

    def test_uncooperative_process_tool_times_out_and_is_terminated(self):
        self.runtime.config.execution_timeout = 0.3
        execution, outcome = self.run_call("ignore_stop", {"seconds": 60})
        self.assertEqual(outcome.kind, "timeout")
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 5))
        self.assertIs(execution.record.state, RequestState.TIMED_OUT)
        self.assert_idle()

    def test_cpu_work_is_limited_to_the_process_worker_count(self):
        running = [self.start_in_background("ignore_stop", {"seconds": 60}, client=f"c{index}") for index in range(2)]
        queued = self.runtime.admit(self.call("hash_benchmark", {"iterations": 100}), "c3")
        self.assertFalse(queued.entry.granted)
        self.assertEqual(self.runtime.scheduler.snapshot()["running_by_pool"], {"cpu": 2})
        quick, _ = self.run_call("increment_counter", {}, client="c4")
        self.assertIs(quick.record.state, RequestState.COMPLETED)
        for execution in running:
            self.runtime.cancel(execution)
        self.assertIsNone(self.runtime.wait_for_grant(queued))
        self.assertIsNone(self.runtime.start(queued, ignore))
        self.assertEqual(self.runtime.wait_for_result(queued).kind, "success")
        self.assert_idle()

    def test_simultaneous_and_duplicate_cpu_cancels_finish_each_request_once(self):
        self.runtime.config.cancel_grace = 1.0
        running = [self.start_in_background("ignore_stop", {"seconds": 60}, client=f"c{index}") for index in range(2)]
        self.assertTrue(wait_until(lambda: all(execution.future.running() for execution in running), 5))
        barrier = threading.Barrier(6, timeout=10)
        answers = []

        def cancel(execution):
            barrier.wait()
            answers.append(self.runtime.cancel(execution))

        threads = [threading.Thread(target=cancel, args=(execution,)) for execution in running * 3]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(sorted(answers), [False] * 4 + [True] * 2)
        for execution in running:
            self.assertEqual(execution.record.describe()["stopping"], "cancelled")
        self.assertEqual(self.runtime.scheduler.snapshot()["running_by_pool"], {"cpu": 2})
        self.assertTrue(wait_until(lambda: all(execution.record.is_terminal for execution in running), 5))
        self.assertEqual([execution.record.state for execution in running], [RequestState.CANCELLED] * 2)
        self.assert_idle()
        snapshot = self.runtime.metrics_snapshot()
        self.assertEqual((snapshot["requests"]["cancelled"], snapshot["requests"]["workers_terminated"]), (2, 2))
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["workers"] == 2, 10))
        self.assertEqual(self.runtime.executor.snapshot()["processes"]["replaced"], 2)
        for _ in range(2):
            self.assertEqual(self.run_call("hash_benchmark", {"iterations": 100})[1].kind, "success")

    def test_a_crashed_cpu_worker_fails_the_request_and_is_replaced(self):
        self.runtime.tools.register(ToolDef("crash_worker", "", {"type": "object"}, "cpu", process_tasks.crash_worker))
        execution, outcome = self.run_call("crash_worker", {})
        self.assertEqual(outcome.kind, "tool_error")
        self.assertIn("exited unexpectedly", outcome.message)
        self.assertTrue(wait_until(lambda: execution.record.is_terminal, 5))
        self.assertIs(execution.record.state, RequestState.FAILED)
        self.assert_idle()
        self.assertTrue(wait_until(lambda: self.runtime.executor.snapshot()["processes"]["workers"] == 2, 10))
        self.assertEqual(self.run_call("hash_benchmark", {"iterations": 100})[1].kind, "success")

    def test_cpu_cancel_racing_completion_settles_once_with_a_consistent_state(self):
        for index in range(10):
            execution = self.start_in_background("hash_benchmark", {"iterations": 2000}, request_id=index)
            accepted = self.runtime.cancel(execution)
            self.runtime.wait_for_result(execution)
            self.assertTrue(wait_until(lambda: execution.record.is_terminal, 5))
            expected = {RequestState.CANCELLED} if accepted else {RequestState.COMPLETED}
            self.assertIn(execution.record.state, expected)
        self.assert_idle()
        requests = self.runtime.metrics_snapshot()["requests"]
        self.assertEqual(requests["completed"] + requests["cancelled"], 10)
        self.assertEqual(requests["workers_terminated"], 0)


class StressTests(RuntimeTestCase):
    config_overrides = {"max_concurrent": 4, "max_per_client": 2, "max_queue": 20, "queue_timeout": 0.3,
                        "execution_timeout": 0.25}

    def test_mixed_cancel_timeout_and_completion_keep_counters_consistent(self):
        problems = []
        outcomes = []
        lock = threading.Lock()
        stop_checking = threading.Event()

        def check_invariants():
            while not stop_checking.is_set():
                found = self.runtime.scheduler.invariant_problems()
                if found:
                    with lock:
                        problems.extend(found)
                time.sleep(0.001)

        def client(index):
            generator = random.Random(index)
            for request in range(15):
                choice = generator.random()
                name, arguments = ("increment_counter", {})
                if choice < 0.3:
                    name, arguments = ("simulate_timeout", {"seconds": generator.choice([0.01, 0.05, 1.0])})
                try:
                    execution = self.runtime.admit(self.call(name, arguments, request), f"client-{index % 5}")
                except Rejected:
                    with lock:
                        outcomes.append("rejected")
                    continue
                if generator.random() < 0.25:
                    threading.Timer(generator.random() * 0.05, self.runtime.cancel, (execution,)).start()
                outcome = self.runtime.wait_for_grant(execution)
                if outcome is None:
                    outcome = self.runtime.start(execution, ignore)
                if outcome is None:
                    outcome = self.runtime.wait_for_result(execution)
                with lock:
                    outcomes.append(outcome.kind)

        checker = threading.Thread(target=check_invariants)
        checker.start()
        workers = [threading.Thread(target=client, args=(index,)) for index in range(12)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        self.assert_idle()
        stop_checking.set()
        checker.join()
        self.assertEqual(problems, [])
        self.assertEqual(len(outcomes), 12 * 15)
        self.assertTrue(wait_until(lambda: self.runtime.lifecycle.active_count() == 0, 5))
        requests = self.runtime.metrics_snapshot()["requests"]
        finished = sum(requests[name] for name in ("completed", "failed", "cancelled", "timed_out", "rejected"))
        self.assertEqual(finished, requests["total"])
        self.assertEqual(requests["total"], 12 * 15)


class ShutdownTests(RuntimeTestCase):
    config_overrides = {"max_concurrent": 2, "cancel_grace": 0.3}
    warm = True

    def test_shutdown_rejects_queued_work_and_stops_running_work(self):
        running = self.start_in_background("analyse_dataset", {"batches": 100, "batch_delay_ms": 200})
        computing = self.start_in_background("ignore_stop", {"seconds": 60}, client="cpu")
        queued = self.runtime.admit(self.call("increment_counter", {}), "other")
        started = time.monotonic()
        self.assertEqual(self.runtime.shutdown(grace=0.2), 0)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.runtime.wait_for_grant(queued).kind, "rejected")
        self.assertIs(queued.record.state, RequestState.CANCELLED)
        self.assertTrue(wait_until(lambda: running.record.state is RequestState.CANCELLED, 2))
        self.assertTrue(wait_until(lambda: computing.record.state is RequestState.CANCELLED, 2))
        with self.assertRaises(Rejected):
            self.runtime.admit(self.call("increment_counter", {}), "late")
        self.assertEqual(self.runtime.scheduler.invariant_problems(), [])

    def test_shutdown_lets_running_work_finish_within_the_grace_period(self):
        running = self.start_in_background("simulate_timeout", {"seconds": 0.2})
        self.assertEqual(self.runtime.shutdown(grace=2.0), 0)
        self.assertTrue(wait_until(lambda: running.record.state is RequestState.COMPLETED, 2))

    def test_shutdown_reports_threads_that_ignore_the_stop_signal(self):
        stuck = self.start_in_background("stubborn_sleep", {"seconds": 3})
        started = time.monotonic()
        self.assertEqual(self.runtime.shutdown(grace=0.1), 1)
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertEqual(stuck.record.describe()["stopping"], "shutdown")


if __name__ == "__main__":
    unittest.main()
