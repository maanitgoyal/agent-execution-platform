"""HTTP routes for agent tasks, shared by the threaded and asyncio servers.

POST /agent/tasks               {"task": "...", "model": "...", "max_iterations": 4, "stream": false}
GET  /agent/tasks/<task_id>     the result and redacted trace of a recent task, or "running"
POST /agent/tasks/<task_id>/cancel
GET  /agent/approvals           pending approvals, approver key required
GET  /agent/approvals/<id>      one approval, approver key required
POST /agent/approvals/<id>/approve
POST /agent/approvals/<id>/reject
"""

import asyncio
import hmac
import json
import os
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from agent.approval import ApprovalError
from agent.models import AgentRequest
from agent.service import AgentBusy, AgentService
from runtime.http import END_OF_CHUNKS, STREAM_HEAD, RequestHead, encode_chunk, json_response, sse_event
from runtime.protocol import is_authorised

Write = Callable[[bytes], Awaitable[None]]
Watch = Callable[[Callable[[], None]], None]
STREAMED_EVENTS = ("task_started", "context_prepared", "model_request", "model_response", "model_error",
                   "tool_selected", "policy_decision", "approval_requested", "tool_queued", "tool_started",
                   "tool_progress", "tool_retrying", "tool_completed", "text_delta", "approval_required")
MAX_TASK_CHARS = 20000


class BadTask(Exception):
    pass


def reply(status: int, reason: str, payload: Dict[str, Any]) -> bytes:
    return json_response(status, reason, payload)

def parse_task(body: bytes, client_id: str) -> Tuple[AgentRequest, bool]:
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise BadTask("body must be a JSON object") from None
    if not isinstance(data, dict):
        raise BadTask("body must be a JSON object")
    unknown = sorted(set(data) - {"task", "model", "max_iterations", "approved_tools", "stream"})
    if unknown:
        raise BadTask("unknown fields: " + ", ".join(unknown))
    task = data.get("task")
    if not isinstance(task, str) or not task.strip() or len(task) > MAX_TASK_CHARS:
        raise BadTask(f"task must be a non-empty string of at most {MAX_TASK_CHARS} characters")
    model = data.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise BadTask("model must be a non-empty string")
    limit = data.get("max_iterations")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise BadTask("max_iterations must be a positive integer")
    approved = data.get("approved_tools", [])
    if not isinstance(approved, list) or not all(isinstance(name, str) for name in approved):
        raise BadTask("approved_tools must be a list of tool names")
    stream = data.get("stream", False)
    if not isinstance(stream, bool):
        raise BadTask("stream must be true or false")
    return AgentRequest(task, model, limit, client_id, []), stream


class AgentHttp:
    def __init__(self, service: AgentService, api_key: str = "", config: Any = None) -> None:
        self.service = service
        self.api_key = api_key
        self.config = config

    def approver_key(self) -> str:
        name = getattr(self.config, "agent_approver_key_env", "AGENT_APPROVER_KEY")
        return os.environ.get(name, "")

    def approver_ok(self, headers: Dict[str, str]) -> bool:
        expected = self.approver_key()
        if not expected or (self.api_key and hmac.compare_digest(expected, self.api_key)):
            return False
        supplied = headers.get("x-approver-key", "")
        if not supplied:
            scheme, _, token = headers.get("authorization", "").partition(" ")
            if scheme.lower() == "approver":
                supplied = token
        return bool(supplied) and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))

    async def handle(self, head: RequestHead, body: bytes, client_id: str, write: Write, watch: Watch) -> bool:
        if not is_authorised(head.headers, self.api_key):
            await write(reply(401, "Unauthorized", {"error": "missing or invalid API key"}))
            return True
        parts = head.path.split("/")
        if len(parts) > 2 and parts[2] == "approvals":
            return await self._approvals(head, parts, write)
        if head.method == "GET":
            found = self.service.describe(parts[3])
            if found is None:
                await write(reply(404, "Not Found", {"error": "unknown task id"}))
            else:
                await write(reply(200, "OK", found))
            return True
        if len(parts) == 5:
            if self.service.cancel(parts[3]):
                await write(reply(202, "Accepted", {"task_id": parts[3], "cancelling": True}))
            else:
                await write(reply(404, "Not Found", {"error": "no running task with that id"}))
            return True
        try:
            request, stream = parse_task(body, client_id)
        except BadTask as problem:
            await write(reply(400, "Bad Request", {"error": str(problem)}))
            return True
        if stream or "text/event-stream" in head.headers.get("accept", ""):
            return await self._stream(request, write, watch)
        watch(lambda: self.service.cancel(request.task_id))
        try:
            result = await self.service.run(request)
        except AgentBusy as problem:
            await write(reply(503, "Service Unavailable", {"error": str(problem)}))
            return True
        await write(reply(200, "OK", result.summary()))
        return True

    async def _approvals(self, head: RequestHead, parts: list, write: Write) -> bool:
        mode = getattr(self.config, "agent_approval_mode", self.service.policy.approval_mode)
        if mode != "interactive":
            await write(reply(403, "Forbidden", {"error": "approval decisions need --agent-approval-mode interactive"}))
            return True
        if not self.approver_key():
            await write(reply(403, "Forbidden", {"error": "set AGENT_APPROVER_KEY before using approval endpoints"}))
            return True
        if self.api_key and hmac.compare_digest(self.approver_key(), self.api_key):
            await write(reply(403, "Forbidden", {"error": "the approver key must be different from the API key"}))
            return True
        if not self.approver_ok(head.headers):
            await write(reply(401, "Unauthorized", {"error": "missing or invalid approver key"}))
            return True
        if head.method == "GET" and len(parts) == 3:
            await write(reply(200, "OK", {"approvals": self.service.approvals.pending()}))
            return True
        if head.method == "GET" and len(parts) == 4:
            record = self.service.approvals.get(parts[3])
            if record is None:
                await write(reply(404, "Not Found", {"error": "unknown approval id"}))
            else:
                await write(reply(200, "OK", record.public()))
            return True
        if head.method != "POST" or len(parts) != 5:
            await write(reply(405, "Method Not Allowed", {"error": "unsupported approval route"}))
            return True
        decision = "approved" if parts[4] == "approve" else "rejected"
        try:
            record = self.service.approvals.decide(parts[3], decision, "approver")
        except ApprovalError as problem:
            reason = {400: "Bad Request", 404: "Not Found", 409: "Conflict", 410: "Gone"}.get(problem.status, "Conflict")
            await write(reply(problem.status, reason, {"error": str(problem)}))
            return True
        await write(reply(200, "OK", record.public()))
        return True

    async def _stream(self, request: AgentRequest, write: Write, watch: Watch) -> bool:
        events: asyncio.Queue = asyncio.Queue()
        broken = False

        def on_event(kind: str, data: Dict[str, Any]) -> None:
            if kind in STREAMED_EVENTS:
                events.put_nowait(dict(data, event=kind))

        async def pump() -> None:
            nonlocal broken
            while True:
                event = await events.get()
                if event is None:
                    return
                if broken:
                    continue
                try:
                    await write(encode_chunk(sse_event(event)))
                except (OSError, asyncio.TimeoutError):
                    broken = True
                    self.service.cancel(request.task_id)

        watch(lambda: self.service.cancel(request.task_id))
        try:
            await write(STREAM_HEAD)
        except (OSError, asyncio.TimeoutError):
            return False
        sender = asyncio.ensure_future(pump())
        try:
            result = await self.service.run(request, on_event=on_event, stream_text=True)
            final: Optional[Dict[str, Any]] = dict(result.summary(), event="final_response")
        except AgentBusy as problem:
            final = {"event": "error", "error": str(problem)}
        events.put_nowait(final)
        events.put_nowait(None)
        await sender
        if broken:
            return False
        try:
            await write(END_OF_CHUNKS)
        except (OSError, asyncio.TimeoutError):
            return False
        return True
