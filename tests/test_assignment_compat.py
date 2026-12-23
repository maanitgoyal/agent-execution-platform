"""Assignment mode regression tests: the course client against server.py with default options."""

import json
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]

def wait_for_port(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("server did not start")

def stop_server(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


class AssignmentCompatTests(unittest.TestCase):
    entry_point = "server.py"

    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.server = subprocess.Popen(
            [sys.executable, "-B", cls.entry_point, "--port", str(cls.port), "--analysis-delay", "0.05"],
            cwd=ROOT,
        )
        cls.addClassCleanup(stop_server, cls.server)
        wait_for_port(cls.port)

    def run_client(self, commands, timeout_option=None):
        lines = "".join(json.dumps(command) + "\n" for command in commands)
        arguments = [sys.executable, "-B", "client.py", "--port", str(self.port)]
        if timeout_option is not None:
            arguments += ["--timeout", str(timeout_option)]
        finished = subprocess.run(arguments, cwd=ROOT, input=lines, capture_output=True, text=True, timeout=60)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        return [json.loads(line) for line in finished.stdout.splitlines() if line.strip()]

    def outcomes(self, events):
        return {event["id"]: event["outcome"] for event in events if event["event"] == "finished"}

    def test_discover_list_and_simple_calls(self):
        events = self.run_client([
            {"op": "discover"}, {"op": "wait"},
            {"op": "list"}, {"op": "wait"},
            {"op": "call", "name": "get_reading", "arguments": {"station_id": "AU01"}}, {"op": "wait"},
            {"op": "call", "name": "get_history", "arguments": {"station_id": "AU01", "limit": 2}}, {"op": "wait"},
        ])
        self.assertEqual(self.outcomes(events), {1: "success", 2: "success", 3: "success", 4: "success"})

    def test_error_mapping(self):
        events = self.run_client([
            {"op": "call", "name": "missing", "arguments": {}}, {"op": "wait"},
            {"op": "call", "name": "get_history", "arguments": {"station_id": "AU01", "limit": 0}}, {"op": "wait"},
            {"op": "call", "name": "get_reading", "arguments": {"station_id": "NOPE"}}, {"op": "wait"},
        ])
        self.assertEqual(self.outcomes(events), {1: "protocol_error", 2: "tool_error", 3: "tool_error"})

    def test_progress_stream(self):
        events = self.run_client([
            {"op": "call", "name": "analyse_readings", "arguments": {"station_id": "AU01"}}, {"op": "wait"},
        ])
        progress = [event["params"]["progress"] for event in events if event["event"] == "progress"]
        self.assertEqual(progress, sorted(progress))
        self.assertGreater(len(progress), 0)
        self.assertEqual(self.outcomes(events), {1: "success"})

    def test_overlapping_calls(self):
        events = self.run_client([
            {"op": "call", "name": "analyse_readings", "arguments": {"station_id": "AU01"}},
            {"op": "call", "name": "analyse_readings", "arguments": {"station_id": "AU02"}},
            {"op": "wait"},
        ])
        order = [event["id"] for event in events if event["event"] == "progress"]
        first_finish = next(index for index, event in enumerate(events) if event["event"] == "finished")
        progress_before_finish = {event["id"] for event in events[:first_finish] if event["event"] == "progress"}
        self.assertEqual(progress_before_finish, {1, 2})
        self.assertIn(1, order)
        self.assertEqual(self.outcomes(events), {1: "success", 2: "success"})

    def test_cancel_then_reuse(self):
        events = self.run_client([
            {"op": "call", "name": "analyse_readings", "arguments": {"station_id": "AU01"}},
            {"op": "cancel", "id": 1},
            {"op": "wait"},
            {"op": "call", "name": "get_reading", "arguments": {"station_id": "AU01"}}, {"op": "wait"},
        ])
        self.assertEqual(self.outcomes(events), {1: "cancelled", 2: "success"})

    def test_client_timeout(self):
        events = self.run_client([
            {"op": "call", "name": "analyse_readings", "arguments": {"station_id": "AU01"}}, {"op": "wait"},
        ], timeout_option=0.1)
        self.assertEqual(self.outcomes(events), {1: "timeout"})


class AsyncAssignmentCompatTests(AssignmentCompatTests):
    entry_point = "server_async.py"


if __name__ == "__main__":
    unittest.main()
