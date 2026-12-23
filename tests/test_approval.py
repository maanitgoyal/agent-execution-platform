"""Approval records are bound to one task, tool and argument set, and expire safely."""

import asyncio
import time
import unittest

from agent.approval import APPROVED, CONSUMED, EXPIRED, REJECTED, ApprovalError, ApprovalStore, argument_fingerprint


class ApprovalStoreTests(unittest.TestCase):
    def test_ids_are_unguessable_and_arguments_are_fingerprinted(self):
        store = ApprovalStore(ttl=30)
        first = store.create("agt_1", "save_note", {"title": "a", "content": "b"}, "client-1")
        second = store.create("agt_1", "save_note", {"title": "a", "content": "b"}, "client-1")
        self.assertTrue(first.approval_id.startswith("apr_"))
        self.assertEqual(len(first.approval_id), 36)
        self.assertNotEqual(first.approval_id, second.approval_id)
        self.assertEqual(first.fingerprint, argument_fingerprint({"content": "b", "title": "a"}))
        self.assertEqual(first.requester, "client-1")
        self.assertGreater(first.expires_at, first.created_at)

    def test_approve_reject_duplicate_and_expiry(self):
        store = ApprovalStore(ttl=30)
        record = store.create("agt_1", "save_note", {"title": "a"}, "ann")
        decided = store.decide(record.approval_id, APPROVED, "approver")
        self.assertEqual(decided.status, APPROVED)
        self.assertEqual(decided.decided_by, "approver")
        with self.assertRaises(ApprovalError) as duplicate:
            store.decide(record.approval_id, APPROVED, "approver")
        self.assertEqual(duplicate.exception.status, 409)
        rejected = store.create("agt_2", "save_note", {"title": "b"}, "ann")
        store.decide(rejected.approval_id, REJECTED, "approver", "no")
        self.assertFalse(store.consume(rejected, "agt_2", "save_note", {"title": "b"}))
        expired = store.create("agt_3", "save_note", {"title": "c"}, "ann")
        expired.expires_at = time.time() - 1
        with self.assertRaises(ApprovalError) as late:
            store.decide(expired.approval_id, APPROVED, "approver")
        self.assertEqual(late.exception.status, 410)
        with self.assertRaises(ApprovalError) as missing:
            store.decide("apr_missing", APPROVED, "approver")
        self.assertEqual(missing.exception.status, 404)

    def test_approval_is_consumed_once_and_bound_to_arguments(self):
        store = ApprovalStore(ttl=30)
        record = store.create("agt_1", "save_note", {"title": "a", "content": "one"}, "ann")
        store.decide(record.approval_id, APPROVED, "approver")
        self.assertFalse(store.consume(record, "agt_1", "save_note", {"title": "a", "content": "two"}))
        self.assertTrue(store.consume(record, "agt_1", "save_note", {"title": "a", "content": "one"}))
        self.assertEqual(record.status, CONSUMED)
        self.assertFalse(store.consume(record, "agt_1", "save_note", {"title": "a", "content": "one"}))

    def test_cancel_wakes_a_waiter_and_blocks_later_approval(self):
        store = ApprovalStore(ttl=30)
        record = store.create("agt_1", "save_note", {"title": "a"}, "ann")

        async def scenario():
            waiter = asyncio.ensure_future(store.wait(record, 5))
            await asyncio.sleep(0)
            store.cancel_task("agt_1")
            return await waiter

        self.assertEqual(asyncio.run(scenario()), "cancelled")
        with self.assertRaises(ApprovalError) as blocked:
            store.decide(record.approval_id, APPROVED, "approver")
        self.assertEqual(blocked.exception.status, 409)

    def test_wait_expires_a_pending_approval(self):
        store = ApprovalStore(ttl=30)
        record = store.create("agt_1", "save_note", {"title": "a"}, "ann")
        self.assertEqual(asyncio.run(store.wait(record, 0.05)), EXPIRED)
        self.assertEqual(record.status, EXPIRED)


if __name__ == "__main__":
    unittest.main()
