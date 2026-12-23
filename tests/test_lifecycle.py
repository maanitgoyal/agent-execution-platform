"""Lifecycle states, legal transitions and the record history."""

import threading
import time
import unittest

from runtime.lifecycle import LifecycleManager, RequestRecord, RequestState

State = RequestState


def new_record() -> RequestRecord:
    return RequestRecord("client", "tool", time.monotonic() + 60)


class TransitionTests(unittest.TestCase):
    def test_normal_path_records_every_duration(self):
        record = new_record()
        self.assertTrue(record.transition(State.QUEUED))
        self.assertTrue(record.transition(State.RUNNING))
        self.assertTrue(record.transition(State.COMPLETED))
        durations = record.durations()
        self.assertTrue(all(value is not None and value >= 0 for value in durations.values()))

    def test_invalid_transitions_are_refused(self):
        record = new_record()
        self.assertFalse(record.transition(State.RUNNING))
        record.transition(State.QUEUED)
        self.assertFalse(record.transition(State.COMPLETED))
        record.transition(State.RUNNING)
        self.assertFalse(record.transition(State.QUEUED))
        record.transition(State.COMPLETED)
        for state in State:
            self.assertFalse(record.transition(state))
        self.assertIs(record.state, State.COMPLETED)

    def test_completed_request_cannot_be_cancelled(self):
        record = new_record()
        record.transition(State.QUEUED)
        record.transition(State.RUNNING)
        record.transition(State.COMPLETED)
        self.assertFalse(record.request_cancel())
        self.assertFalse(record.transition(State.CANCELLED))

    def test_duplicate_cancel_requests_are_safe(self):
        record = new_record()
        record.transition(State.QUEUED)
        self.assertTrue(record.request_cancel())
        self.assertFalse(record.request_cancel())
        self.assertTrue(record.transition(State.CANCELLED))
        self.assertFalse(record.transition(State.CANCELLED))

    def test_queued_request_can_be_cancelled_or_time_out(self):
        cancelled = new_record()
        cancelled.transition(State.QUEUED)
        self.assertTrue(cancelled.transition(State.CANCELLED))
        expired = new_record()
        expired.transition(State.QUEUED)
        self.assertTrue(expired.transition(State.TIMED_OUT))
        self.assertIsNone(expired.durations()["execution"])

    def test_only_one_final_state_wins_a_race(self):
        for _ in range(50):
            record = new_record()
            record.transition(State.QUEUED)
            record.transition(State.RUNNING)
            wins = []
            barrier = threading.Barrier(4)

            def attempt(state):
                barrier.wait()
                if record.transition(state):
                    wins.append(state)

            threads = [threading.Thread(target=attempt, args=(state,)) for state in
                       (State.COMPLETED, State.FAILED, State.CANCELLED, State.TIMED_OUT)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(len(wins), 1)
            self.assertIs(record.state, wins[0])


class ManagerTests(unittest.TestCase):
    def test_settled_records_move_to_bounded_history(self):
        manager = LifecycleManager(history_limit=3)
        records = [manager.create("c", "tool", time.monotonic() + 60) for _ in range(5)]
        self.assertEqual(manager.active_count(), 5)
        for record in records:
            record.transition(State.QUEUED)
            record.transition(State.FAILED, "boom")
            manager.settle(record)
        self.assertEqual(manager.active_count(), 0)
        self.assertIsNone(manager.get(records[0].request_id))
        described = manager.describe(records[-1].request_id)
        self.assertEqual(described["state"], "FAILED")
        self.assertNotIn("client", str(described))
        self.assertEqual(len(manager.recent(10)), 3)


if __name__ == "__main__":
    unittest.main()
