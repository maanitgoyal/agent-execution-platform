"""Thread pool, process pool and async execution paths."""

import asyncio
import concurrent.futures
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import time
import unittest
from multiprocessing import shared_memory

from runtime.executor import ProcessContext, ToolExecutor
from runtime.process_pool import ProcessWorkerPool, WorkerLost, WorkerTerminated
from runtime.registry import RuntimeView, ToolCancelled, ToolDef
from tests import process_tasks
from tools import portfolio

VIEW = RuntimeView(metrics_snapshot=dict, job_status=lambda job_id: None)


def ignore(done, total=None):
    return None

def tool(name, category, handler, **options):
    return ToolDef(name, name, {"type": "object"}, category, handler, **options)


class ThreadExecutionTests(unittest.TestCase):
    def setUp(self):
        self.executor = ToolExecutor(thread_workers=2, process_workers=1)

    def tearDown(self):
        self.executor.shutdown()

    def run_tool(self, definition, arguments):
        stop = self.executor.new_stop_signal(definition)
        context = self.executor.make_context(definition, stop, ignore, None, 0.0, VIEW)
        return self.executor.submit(definition, arguments, context)

    def test_result_and_exception_propagate(self):
        echo = tool("echo", "blocking_io", lambda arguments, context: arguments["value"])
        broken = tool("broken", "blocking_io", portfolio.simulate_failure)
        self.assertEqual(self.run_tool(echo, {"value": 7}).result(5), 7)
        with self.assertRaises(ValueError):
            self.run_tool(broken, {}).result(5)
        threads = self.executor.snapshot()["threads"]
        self.assertEqual((threads["completed"], threads["failed"], threads["active"]), (1, 1, 0))

    def test_thread_pool_is_bounded(self):
        lock = threading.Lock()
        state = {"active": 0, "peak": 0}

        def busy(arguments, context):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.1)
            with lock:
                state["active"] -= 1

        definition = tool("busy", "blocking_io", busy)
        futures = [self.run_tool(definition, {}) for _ in range(6)]
        concurrent.futures.wait(futures, timeout=10)
        self.assertEqual(state["peak"], 2)
        self.assertEqual(self.executor.snapshot()["threads"]["active"], 0)

    def test_async_tool_without_a_loop_runs_in_a_worker_thread(self):
        definition = tool("fetch", "async_io", portfolio.fetch_remote_data)
        result = self.run_tool(definition, {"delay_ms": 10}).result(5)
        self.assertEqual(result["delay_ms"], 10)

    def test_async_tool_runs_on_the_event_loop_without_blocking_it(self):
        definition = tool("fetch", "async_io", portfolio.fetch_remote_data)

        async def scenario():
            loop = asyncio.get_running_loop()
            ticks = 0
            futures = [asyncio.wrap_future(self.run_tool_on(definition, loop)) for _ in range(20)]
            gathered = asyncio.gather(*futures)
            while not gathered.done():
                ticks += 1
                await asyncio.sleep(0.005)
            return await gathered, ticks

        results, ticks = asyncio.run(scenario())
        self.assertEqual(len(results), 20)
        self.assertGreater(ticks, 5)
        snapshot = self.executor.snapshot()
        self.assertEqual(snapshot["threads"]["active"], 0)
        self.assertEqual(snapshot["async"]["completed"], 20)

    def run_tool_on(self, definition, loop):
        stop = self.executor.new_stop_signal(definition)
        context = self.executor.make_context(definition, stop, ignore, None, 0.0, VIEW)
        return self.executor.submit(definition, {"delay_ms": 100}, context, loop)

    def test_submit_after_shutdown_fails(self):
        self.executor.shutdown()
        with self.assertRaises(RuntimeError):
            self.run_tool(tool("echo", "blocking_io", lambda arguments, context: 1), {})


class ProcessExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.executor = ToolExecutor(thread_workers=2, process_workers=2)
        cls.executor.warm_up()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown()

    def submit(self, handler, arguments, deadline=None):
        definition = tool(handler.__name__, "cpu", handler)
        stop = self.executor.new_stop_signal(definition)
        context = self.executor.make_context(definition, stop, ignore, deadline, 0.0, VIEW)
        return self.executor.submit(definition, arguments, context), stop, context

    def test_process_context_is_picklable(self):
        _, _, context = self.submit(portfolio.hash_benchmark, {"iterations": 1}, time.monotonic() + 5)
        self.assertIsInstance(context, ProcessContext)
        restored = pickle.loads(pickle.dumps(context))
        self.assertFalse(restored.stop.is_set())
        self.assertGreater(restored.remaining(), 0)

    def test_cpu_tool_runs_in_another_process(self):
        future, _, _ = self.submit(portfolio.hash_benchmark, {"iterations": 1000})
        result = future.result(30)
        self.assertNotEqual(result["worker_pid"], os.getpid())
        self.assertTrue(wait_for(lambda: self.executor.snapshot()["processes"]["busy"] == 0))

    def test_cpu_tool_stops_when_the_shared_event_is_set(self):
        future, stop, _ = self.submit(portfolio.hash_benchmark, {"iterations": 5_000_000})
        self.assertTrue(wait_for(lambda: future.running()))
        started = time.monotonic()
        stop.set()
        with self.assertRaises(ToolCancelled):
            future.result(10)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_cpu_tool_errors_cross_the_process_boundary(self):
        future, _, _ = self.submit(portfolio.matrix_multiply, {"size": "bad"})
        with self.assertRaises(TypeError):
            future.result(30)


class ProcessPoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = ProcessWorkerPool(2)

    def tearDown(self):
        self.pool.shutdown(wait=False)

    def test_terminating_one_task_leaves_the_others_running_and_heals_the_pool(self):
        stuck = self.pool.submit(process_tasks.spin_forever)
        neighbour = self.pool.submit(process_tasks.sleep_then_return, 0.5, "ok")
        self.assertTrue(wait_for(lambda: stuck.running() and neighbour.running()))
        self.assertTrue(self.pool.terminate(stuck))
        with self.assertRaises(WorkerTerminated):
            stuck.result(10)
        self.assertEqual(neighbour.result(10), "ok")
        self.assertTrue(wait_for(lambda: self.pool.snapshot()["workers"] == 2))
        self.assertEqual(self.pool.submit(os.getpid).result(10) > 0, True)
        snapshot = self.pool.snapshot()
        self.assertEqual((snapshot["terminated"], snapshot["replaced"]), (1, 1))

    def test_terminate_ignores_finished_and_unknown_futures(self):
        done = self.pool.submit(os.getpid)
        done.result(10)
        self.assertFalse(self.pool.terminate(done))
        self.assertFalse(self.pool.terminate(concurrent.futures.Future()))

    def test_a_crashing_worker_is_reported_and_replaced(self):
        crashed = self.pool.submit(os._exit, 3)
        with self.assertRaises(WorkerLost):
            crashed.result(10)
        self.assertEqual(self.pool.submit(process_tasks.sleep_then_return, 0, 5).result(10), 5)

    def test_work_beyond_the_worker_count_waits_for_a_free_worker(self):
        futures = [self.pool.submit(process_tasks.sleep_then_return, 0.2, index) for index in range(5)]
        self.assertEqual([future.result(10) for future in futures], list(range(5)))
        self.assertLessEqual(self.pool.snapshot()["busy"], 2)

    def test_unpicklable_results_become_errors(self):
        with self.assertRaises(RuntimeError):
            self.pool.submit(process_tasks.return_lock).result(10)
        self.assertEqual(self.pool.submit(process_tasks.sleep_then_return, 0, 1).result(10), 1)

    def test_shutdown_cancels_pending_work_and_kills_busy_workers(self):
        busy = [self.pool.submit(process_tasks.spin_forever) for _ in range(2)]
        pending = self.pool.submit(os.getpid)
        self.assertTrue(wait_for(lambda: all(future.running() for future in busy)))
        started = time.monotonic()
        self.pool.shutdown(wait=False)
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(pending.cancelled())
        for future in busy:
            with self.assertRaises(WorkerLost):
                future.result(5)

    def test_simultaneous_terminations_replace_each_worker_once(self):
        stuck = [self.pool.submit(process_tasks.spin_forever) for _ in range(2)]
        waiting = self.pool.submit(process_tasks.sleep_then_return, 0, "after")
        self.assertTrue(wait_for(lambda: all(future.running() for future in stuck)))
        barrier = threading.Barrier(4, timeout=10)
        answers = []

        def cancel(future):
            barrier.wait()
            answers.append(self.pool.terminate(future))

        threads = [threading.Thread(target=cancel, args=(future,)) for future in stuck + stuck]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(sorted(answers), [False, False, True, True])
        for future in stuck:
            with self.assertRaises(WorkerTerminated):
                future.result(10)
        self.assertEqual(waiting.result(10), "after")
        self.assertTrue(wait_for(lambda: self.pool.snapshot()["workers"] == 2))
        snapshot = self.pool.snapshot()
        self.assertEqual((snapshot["terminated"], snapshot["replaced"], snapshot["busy"]), (2, 2, 0))
        self.assertEqual(sorted(self.pool.submit(process_tasks.sleep_then_return, 0, n).result(10) for n in (1, 2)), [1, 2])

    def test_no_worker_process_outlives_shutdown_even_after_a_crash(self):
        before = set(multiprocessing.active_children())
        crashed = self.pool.submit(os._exit, 3)
        with self.assertRaises(WorkerLost):
            crashed.result(10)
        self.pool.submit(process_tasks.spin_forever)
        self.pool.shutdown(wait=False)
        self.assertTrue(wait_for(lambda: not [child for child in multiprocessing.active_children() if child not in before]))
        self.assertEqual(self.pool.snapshot()["workers"], 0)


class SharedMemoryOwnershipTests(unittest.TestCase):
    def test_stop_flag_segment_is_removed_once_after_cancel_kill_and_shutdown(self):
        executor = ToolExecutor(thread_workers=1, process_workers=2)
        executor.warm_up()
        definition = tool("cooperative_spin", "cpu", process_tasks.cooperative_spin)
        stop = executor.new_stop_signal(definition)
        cooperative = executor.submit(definition, {}, executor.make_context(definition, stop, ignore, None, 0.0, VIEW))
        stubborn_definition = tool("ignore_stop", "cpu", process_tasks.ignore_stop)
        stubborn_stop = executor.new_stop_signal(stubborn_definition)
        stubborn_context = executor.make_context(stubborn_definition, stubborn_stop, ignore, None, 0.0, VIEW)
        stubborn = executor.submit(stubborn_definition, {}, stubborn_context)
        self.assertTrue(wait_for(lambda: cooperative.running() and stubborn.running()))
        stop.set()
        with self.assertRaises(ToolCancelled):
            cooperative.result(10)
        self.assertTrue(executor.terminate(stubborn))
        with self.assertRaises(WorkerTerminated):
            stubborn.result(10)
        name = stop.name
        executor.shutdown()
        executor.shutdown()
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)

    def test_resource_tracker_reports_no_errors_or_leaks(self):
        script = (
            "from runtime.executor import ToolExecutor\n"
            "from runtime.registry import RuntimeView, ToolDef\n"
            "from tests import process_tasks\n"
            "from tools import portfolio\n"
            "view = RuntimeView(metrics_snapshot=dict, job_status=lambda job_id: None)\n"
            "executor = ToolExecutor(1, 2)\n"
            "executor.warm_up()\n"
            "def run(handler, arguments):\n"
            "    definition = ToolDef('t', 't', {}, 'cpu', handler)\n"
            "    stop = executor.new_stop_signal(definition)\n"
            "    context = executor.make_context(definition, stop, lambda *a: None, None, 0.0, view)\n"
            "    return executor.submit(definition, arguments, context), stop\n"
            "done, _ = run(portfolio.hash_benchmark, {'iterations': 1000})\n"
            "done.result(30)\n"
            "stuck, _ = run(process_tasks.ignore_stop, {})\n"
            "import time\n"
            "while not stuck.running():\n"
            "    time.sleep(0.01)\n"
            "executor.terminate(stuck)\n"
            "try:\n"
            "    stuck.result(30)\n"
            "except Exception:\n"
            "    pass\n"
            "run(portfolio.hash_benchmark, {'iterations': 1000})[0].result(30)\n"
            "executor.shutdown()\n"
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        completed = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("KeyError", completed.stderr)
        self.assertNotIn("leaked", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)


def wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


if __name__ == "__main__":
    unittest.main()
