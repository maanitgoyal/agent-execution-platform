"""Turn parsed JSON-RPC messages into replies or validated tool calls."""

import hmac
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Union

from app_support import VERSION, error, progress, result
from support.python.student_tools import parse_json

from runtime.http import encode_chunk, sse_event
from runtime.registry import ToolDef, ToolRegistry


TIMING_KEY = "io.runtime/timing"


@dataclass
class Reply:
    status: int
    reason: str
    payload: Optional[Dict[str, Any]]


@dataclass
class ToolCall:
    request_id: Any
    tool: ToolDef
    arguments: Dict[str, Any]
    progress_token: Optional[Any]
    wants_timing: bool = False

    @property
    def streaming(self) -> bool:
        return self.progress_token is not None and self.tool.supports_streaming


@dataclass
class CancelNotice:
    request_id: Any


def tool_result_payload(request_id: Any, value: Any, failed: bool = False,
                        timing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    text = value if failed else json.dumps(value, ensure_ascii=False, allow_nan=False)
    fields: Dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": failed}
    if timing is not None:
        fields["_meta"] = {TIMING_KEY: timing}
    return result(request_id, fields)

def parse_message(body: bytes) -> Union[Dict[str, Any], Reply]:
    try:
        return parse_json(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return Reply(400, "Bad Request", error(None, -32700, "Parse error"))

def readable_id(message: Any) -> Any:
    if not isinstance(message, dict):
        return None
    request_id = message.get("id")
    if isinstance(request_id, str) or (isinstance(request_id, int) and not isinstance(request_id, bool)):
        return request_id
    return None

def is_authorised(headers: Dict[str, str], api_key: str) -> bool:
    if not api_key:
        return True
    supplied = headers.get("x-api-key", "")
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    return hmac.compare_digest(supplied.encode("utf-8"), api_key.encode("utf-8"))

def valid_envelope(message: Any) -> bool:
    return (
        isinstance(message, dict)
        and message.get("jsonrpc") == "2.0"
        and isinstance(message.get("method"), str)
        and readable_id(message) is not None
        and isinstance(message.get("params", {}), dict)
    )

def cancel_target(message: Any) -> Any:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return None
    if message.get("method") != "notifications/cancelled" or "id" in message:
        return None
    params = message.get("params")
    return readable_id({"id": params.get("requestId")}) if isinstance(params, dict) else None

def plan_request(
    message: Any, headers: Dict[str, str], tools: ToolRegistry, api_key: str
) -> Union[Reply, ToolCall, CancelNotice]:
    request_id = readable_id(message)
    if not is_authorised(headers, api_key):
        return Reply(401, "Unauthorized", error(request_id, -32001, "Unauthorized"))
    target = cancel_target(message)
    if target is not None:
        return CancelNotice(target)
    if not valid_envelope(message):
        return Reply(400, "Bad Request", error(request_id, -32600, "Invalid Request"))
    method = message["method"]
    params = message.get("params", {})
    if method == "server/discover":
        return Reply(200, "OK", result(request_id, {"supportedVersions": [VERSION], "capabilities": {"tools": {}}}))
    if method == "tools/list":
        return Reply(200, "OK", result(request_id, {"tools": tools.list_tools()}))
    if method != "tools/call":
        return Reply(404, "Not Found", error(request_id, -32601, "Method not found"))
    name = params.get("name")
    tool = tools.get(name) if isinstance(name, str) else None
    if tool is None:
        return Reply(400, "Bad Request", error(request_id, -32602, "Unknown tool"))
    arguments = params.get("arguments")
    try:
        tools.validate_arguments(tool, arguments)
    except ValueError as problem:
        return Reply(200, "OK", tool_result_payload(request_id, str(problem), failed=True))
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    return ToolCall(request_id, tool, arguments, meta.get("progressToken"), meta.get(TIMING_KEY) is True)

def outcome_reply(call: ToolCall, kind: str, value: Any = None, message: str = "",
                  timing: Optional[Dict[str, Any]] = None) -> Optional[Reply]:
    timing = timing if call.wants_timing else None
    if kind == "success":
        return Reply(200, "OK", tool_result_payload(call.request_id, value, timing=timing))
    if kind in ("tool_error", "timeout", "cancelled"):
        return Reply(200, "OK", tool_result_payload(call.request_id, message, failed=True, timing=timing))
    if kind == "queue_timeout":
        return Reply(503, "Service Unavailable", error(call.request_id, -32002, message))
    if kind == "rejected":
        return Reply(503, "Service Unavailable", error(call.request_id, -32000, message))
    return None

def progress_chunk(token: Any, items: Iterable[tuple]) -> bytes:
    events = b"".join(sse_event(progress(token, done, total)) for done, total in items)
    return encode_chunk(events)
