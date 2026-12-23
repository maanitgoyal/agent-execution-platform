"""HTTP/1.1 request parsing and response framing shared by both servers."""

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from app_support import error

HEADER_LIMIT = 16 * 1024
BODY_LIMIT = 1024 * 1024
STREAM_HEAD = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/event-stream\r\n"
    b"Cache-Control: no-cache\r\n"
    b"Transfer-Encoding: chunked\r\n"
    b"\r\n"
)
END_OF_CHUNKS = b"0\r\n\r\n"


class HttpError(Exception):
    def __init__(self, status: int, reason: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason


@dataclass
class RequestHead:
    method: str
    path: str
    headers: Dict[str, str]
    content_length: int


def find_head(buffer: bytes, agent_routes: bool = False) -> Optional[Tuple[RequestHead, bytes]]:
    end = buffer.find(b"\r\n\r\n")
    if end < 0:
        if len(buffer) > HEADER_LIMIT:
            raise HttpError(431, "Request Header Fields Too Large", "request headers are too large")
        return None
    if end > HEADER_LIMIT:
        raise HttpError(431, "Request Header Fields Too Large", "request headers are too large")
    return parse_request_head(buffer[:end], agent_routes), buffer[end + 4:]

def is_agent_route(method: str, path: str) -> bool:
    parts = path.split("/")
    if parts[:2] != ["", "agent"]:
        return False
    if parts[2:3] == ["approvals"]:
        if len(parts) == 3:
            return method == "GET"
        if len(parts) == 4 and parts[3]:
            return method == "GET"
        return len(parts) == 5 and bool(parts[3]) and parts[4] in ("approve", "reject") and method == "POST"
    if parts[:3] != ["", "agent", "tasks"]:
        return False
    if len(parts) == 3:
        return method == "POST"
    if len(parts) == 4 and parts[3]:
        return method == "GET"
    return len(parts) == 5 and bool(parts[3]) and parts[4] == "cancel" and method == "POST"

def parse_request_head(header_bytes: bytes, agent_routes: bool = False) -> RequestHead:
    lines = header_bytes.decode("iso-8859-1").split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise HttpError(400, "Bad Request", "malformed request line")
    method, path, _version = parts
    headers: Dict[str, str] = {}
    lengths = []
    for line in lines[1:]:
        name, separator, value = line.partition(":")
        if not separator or not name or name != name.strip():
            raise HttpError(400, "Bad Request", "malformed header line")
        key = name.lower()
        value = value.strip()
        if key == "transfer-encoding":
            raise HttpError(400, "Bad Request", "request bodies must use Content-Length")
        if key == "content-length":
            lengths.append(value)
        else:
            headers.setdefault(key, value)
    if agent_routes and is_agent_route(method, path):
        lengths = lengths or ["0"]
    elif method != "POST":
        raise HttpError(405, "Method Not Allowed", "only POST is supported")
    elif path != "/mcp":
        raise HttpError(404, "Not Found", "unknown path")
    if len(lengths) != 1 or not (lengths[0].isascii() and lengths[0].isdigit()):
        raise HttpError(400, "Bad Request", "exactly one numeric Content-Length is required")
    content_length = int(lengths[0])
    if content_length > BODY_LIMIT:
        raise HttpError(413, "Payload Too Large", "request body is too large")
    return RequestHead(method, path, headers, content_length)

def json_response(status: int, reason: str, payload: Optional[Dict[str, Any]], close: bool = False) -> bytes:
    raw = b"" if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    lines = [f"HTTP/1.1 {status} {reason}", "Content-Type: application/json", f"Content-Length: {len(raw)}"]
    if close:
        lines.append("Connection: close")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + raw

def http_error_response(problem: HttpError) -> bytes:
    return json_response(problem.status, problem.reason, error(None, -32600, str(problem)), close=True)

def encode_chunk(payload: bytes) -> bytes:
    return f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n"

def sse_event(message: Dict[str, Any]) -> bytes:
    text = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return ("data: " + text + "\n\n").encode("utf-8")
