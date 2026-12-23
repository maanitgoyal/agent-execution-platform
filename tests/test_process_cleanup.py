"""Worker processes must not outlive the server, whether it stops cleanly or is killed."""

import json
import os
import signal
import subprocess
import sys
import time
import unittest

from tests.helpers import Client, wait_until
from tests.test_assignment_compat import ROOT, free_port, wait_for_port


def process_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    exit_code = ctypes.c_ulong()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
    kernel32.CloseHandle(handle)
    return exit_code.value == 259

def start_server(entry_point: str, *extra: str):
    port = free_port()
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        [sys.executable, "-B", entry_point, "--port", str(port), "--tool-set", "full", "--process-workers", "2", *extra],
        cwd=ROOT, creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_port(port, 30)
    except BaseException:
        stop_for_good(process)
        raise
    return process, port

def stop_for_good(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(10)

def worker_pids(port: int) -> set:
    client = Client(port)
    try:
        pids = set()
        for request_id in range(8):
            response = client.call("hash_benchmark", {"iterations": 20000}, request_id=request_id)
            pids.add(json.loads(response.tool_text)["worker_pid"])
        return pids
    finally:
        client.close()

def send_stop(process: subprocess.Popen) -> None:
    if os.name == "nt":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.terminate()


class ProcessCleanupTests(unittest.TestCase):
    def check(self, entry_point: str, graceful: bool):
        process, port = start_server(entry_point)
        try:
            pids = worker_pids(port)
            self.assertTrue(pids)
            if graceful:
                send_stop(process)
                self.assertEqual(process.wait(timeout=20), 0)
            else:
                process.kill()
                process.wait(timeout=10)
            self.assertTrue(wait_until(lambda: not any(process_alive(pid) for pid in pids), 10))
        finally:
            stop_for_good(process)

    def check_running_cpu_call(self, entry_point: str):
        process, port = start_server(entry_point, "--shutdown-grace", "0.5")
        try:
            caller = Client(port, timeout=30)
            observer = Client(port)
            self.addCleanup(caller.close)
            self.addCleanup(observer.close)
            caller.send("tools/call", {"name": "hash_benchmark", "arguments": {"iterations": 5_000_000}}, request_id=1)

            def busy_workers():
                metrics = json.loads(observer.call("get_server_metrics", {}, request_id=2).tool_text)
                return metrics["executor"]["processes"]["busy"]

            self.assertTrue(wait_until(lambda: busy_workers() == 1, 10))
            send_stop(process)
            reply = caller.read_response().tool_text
            self.assertEqual(process.wait(timeout=20), 0)
            self.assertNotIn("exited unexpectedly", reply)
            self.assertTrue(reply == "server is shutting down" or json.loads(reply)["iterations"] == 5_000_000, reply)
        finally:
            stop_for_good(process)

    def test_threaded_server_stop_signal_does_not_kill_busy_workers(self):
        self.check_running_cpu_call("server.py")

    def test_async_server_stop_signal_does_not_kill_busy_workers(self):
        self.check_running_cpu_call("server_async.py")

    def test_threaded_server_stops_cleanly(self):
        self.check("server.py", graceful=True)

    def test_async_server_stops_cleanly(self):
        self.check("server_async.py", graceful=True)

    def test_workers_exit_when_threaded_server_is_killed(self):
        self.check("server.py", graceful=False)

    def test_workers_exit_when_async_server_is_killed(self):
        self.check("server_async.py", graceful=False)


if __name__ == "__main__":
    unittest.main()
