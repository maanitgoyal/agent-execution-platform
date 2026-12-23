"""Pending tool approvals. A decision is bound to one task, tool and argument set."""

import asyncio
import hashlib
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


PENDING = "pending"
APPROVED = "approved"
REJECTED = "rejected"
EXPIRED = "expired"
CANCELLED = "cancelled"
CONSUMED = "consumed"


def argument_fingerprint(arguments: Dict[str, Any]) -> str:
    raw = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def new_approval_id() -> str:
    return "apr_" + secrets.token_hex(16)


@dataclass
class ApprovalRecord:
    approval_id: str
    task_id: str
    tool: str
    arguments: Dict[str, Any]
    fingerprint: str
    requester: str
    created_at: float
    expires_at: float
    status: str = PENDING
    decided_by: str = ""
    decided_at: float = 0.0
    reason: str = ""
    loop: Optional[asyncio.AbstractEventLoop] = field(default=None, repr=False)
    waiter: Optional[asyncio.Future] = field(default=None, repr=False)

    def public(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "task_id": self.task_id,
            "tool": self.tool,
            "arguments": self.arguments,
            "requester": self.requester,
            "status": self.status,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at or None,
            "reason": self.reason,
        }


class ApprovalError(Exception):
    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


class ApprovalStore:
    """In-memory approval records. They disappear when the process restarts."""

    def __init__(self, ttl: float = 120.0, history_limit: int = 200) -> None:
        self.ttl = ttl
        self.history_limit = history_limit
        self._lock = threading.Lock()
        self._records: Dict[str, ApprovalRecord] = {}
        self._order: List[str] = []

    def create(self, task_id: str, tool: str, arguments: Dict[str, Any], requester: str) -> ApprovalRecord:
        now = time.time()
        record = ApprovalRecord(new_approval_id(), task_id, tool, dict(arguments), argument_fingerprint(arguments),
                                requester, now, now + self.ttl)
        with self._lock:
            self._records[record.approval_id] = record
            self._order.append(record.approval_id)
            self._trim()
        return record

    def get(self, approval_id: str) -> Optional[ApprovalRecord]:
        with self._lock:
            record = self._records.get(approval_id)
            if record is not None:
                self._expire_locked(record)
            return record

    def pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            found = []
            for approval_id in self._order:
                record = self._records[approval_id]
                self._expire_locked(record)
                if record.status == PENDING:
                    found.append(record.public())
            return found

    def decide(self, approval_id: str, decision: str, approver: str, reason: str = "") -> ApprovalRecord:
        if decision not in (APPROVED, REJECTED):
            raise ApprovalError("decision must be approve or reject", 400)
        with self._lock:
            record = self._records.get(approval_id)
            if record is None:
                raise ApprovalError("unknown approval id", 404)
            self._expire_locked(record)
            if record.status == EXPIRED:
                raise ApprovalError("this approval has expired", 410)
            if record.status == CANCELLED:
                raise ApprovalError("the task was cancelled before a decision", 409)
            if record.status != PENDING:
                raise ApprovalError(f"this approval was already {record.status}", 409)
            record.status = decision
            record.decided_by = approver
            record.decided_at = time.time()
            record.reason = reason
            self._wake(record)
            return record

    def cancel_task(self, task_id: str) -> None:
        with self._lock:
            for record in self._records.values():
                if record.task_id == task_id and record.status == PENDING:
                    record.status = CANCELLED
                    record.reason = "the task was cancelled"
                    record.decided_at = time.time()
                    self._wake(record)

    async def wait(self, record: ApprovalRecord, timeout: float) -> str:
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()
        with self._lock:
            record.loop = loop
            record.waiter = waiter
            self._expire_locked(record)
            if record.status != PENDING and not waiter.done():
                waiter.set_result(record.status)
        try:
            return await asyncio.wait_for(waiter, timeout)
        except asyncio.TimeoutError:
            with self._lock:
                if record.status == PENDING:
                    record.status = EXPIRED
                    record.reason = "the approval expired"
                    record.decided_at = time.time()
            return EXPIRED
        except asyncio.CancelledError:
            with self._lock:
                if record.status == PENDING:
                    record.status = CANCELLED
                    record.reason = "the task was cancelled"
                    record.decided_at = time.time()
            raise

    def consume(self, record: ApprovalRecord, task_id: str, tool: str, arguments: Dict[str, Any]) -> bool:
        with self._lock:
            self._expire_locked(record)
            matched = (record.status == APPROVED and record.task_id == task_id and record.tool == tool
                       and record.fingerprint == argument_fingerprint(arguments))
            if matched:
                record.status = CONSUMED
            return matched

    def _expire_locked(self, record: ApprovalRecord) -> None:
        if record.status == PENDING and time.time() >= record.expires_at:
            record.status = EXPIRED
            record.reason = "the approval expired"
            record.decided_at = time.time()
            self._wake(record)

    def _wake(self, record: ApprovalRecord) -> None:
        loop, waiter = record.loop, record.waiter
        if loop is None or waiter is None or waiter.done():
            return
        try:
            loop.call_soon_threadsafe(lambda: waiter.done() or waiter.set_result(record.status))
        except RuntimeError:
            pass

    def _trim(self) -> None:
        while len(self._order) > self.history_limit:
            approval_id = self._order.pop(0)
            record = self._records.get(approval_id)
            if record is not None and record.status == PENDING:
                self._order.insert(0, approval_id)
                return
            self._records.pop(approval_id, None)
