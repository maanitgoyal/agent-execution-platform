"""Client entry point. Implement socket exchanges and per-call state here."""

import json
import re
import socket
import sys
import threading
import time

from app_support import VERSION, client_options, emit, request
from support.python.student_tools import parse_json

BODY_LIMIT = 4 * 1024 * 1024

class ResponseError(Exception):
    def __init__(self, status=None):
        self.status = status

def recv_more(sock, deadline, buf):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError()
    sock.settimeout(left)
    data = sock.recv(4096)
    if not data:
        raise ConnectionError("connection closed")
    return buf + data

def read_headers(sock, deadline):
    buf = b""
    while b"\r\n\r\n" not in buf:
        buf = recv_more(sock, deadline, buf)
        if len(buf) > 16 * 1024 and b"\r\n\r\n" not in buf:
            raise ConnectionError("headers too large")
    header_bytes, buf = buf.split(b"\r\n\r\n", 1)
    header_text = header_bytes.decode("iso-8859-1")
    try:
        status = int(header_text.split("\r\n", 1)[0].split(" ", 2)[1])
    except (IndexError, ValueError):
        raise ConnectionError("bad status line")
    fields = {}
    lengths = []
    encodings = []
    for line in header_text.split("\r\n")[1:]:
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        key = name.lower()
        value = value.strip()
        if key == "content-length":
            lengths.append(value)
        elif key == "transfer-encoding":
            encodings.append(value)
        else:
            fields.setdefault(key, value)
    if len(lengths) > 1 or len(encodings) > 1:
        raise ConnectionError("duplicate framing header")
    if lengths and encodings:
        raise ConnectionError("conflicting framing")
    if lengths:
        if not lengths[0].isdigit():
            raise ConnectionError("invalid content length")
        fields["content-length"] = lengths[0]
    if encodings:
        if encodings[0].lower() != "chunked":
            raise ConnectionError("invalid transfer encoding")
        fields["transfer-encoding"] = encodings[0]
    return status, fields, buf

def read_line(sock, deadline, buf):
    while b"\r\n" not in buf:
        buf = recv_more(sock, deadline, buf)
        if len(buf) > 16 * 1024 and b"\r\n" not in buf:
            raise ConnectionError("chunk header too large")
    line, buf = buf.split(b"\r\n", 1)
    return line, buf

def read_exact(sock, deadline, buf, need):
    while len(buf) < need:
        buf = recv_more(sock, deadline, buf)
    return buf[:need], buf[need:]

def take_events(sse_buf, call_id, token, state, status):
    while b"\n\n" in sse_buf:
        raw_event, sse_buf = sse_buf.split(b"\n\n", 1)
        data = None
        for line in raw_event.split(b"\n"):
            if line.startswith(b"data:"):
                data = line[5:]
                if data.startswith(b" "):
                    data = data[1:]
        if data is None:
            continue
        try:
            obj = parse_json(data.decode("utf-8"))
        except (UnicodeError, ValueError):
            raise ResponseError(status)
        if not isinstance(obj, dict):
            raise ResponseError(status)
        if obj.get("method") == "notifications/progress":
            note_progress(obj, call_id, token, state, status)
            continue
        if obj.get("method") is not None or state["final"] is not None:
            raise ResponseError(status)
        state["final"] = obj
    return sse_buf

def note_progress(obj, call_id, token, state, status):
    params = obj.get("params")
    if not isinstance(params, dict) or params.get("progressToken") != token:
        raise ResponseError(status)
    value = params.get("progress")
    if type(value) not in (int, float):
        raise ResponseError(status)
    if state["last"] is not None and value <= state["last"]:
        raise ResponseError(status)
    if state["final"] is not None:
        raise ResponseError(status)
    state["last"] = value
    emit("progress", id=call_id, token=token, params=params)

def read_chunked(sock, deadline, buf, call_id, token, status):
    state = {"last": None, "final": None}
    sse_buf = b""
    total = 0
    while True:
        line, buf = read_line(sock, deadline, buf)
        size_text = line.split(b";", 1)[0].strip()
        try:
            size = int(size_text, 16)
        except ValueError:
            raise ConnectionError("bad chunk size")
        if size == 0:
            while True:
                trailer, buf = read_line(sock, deadline, buf)
                if trailer == b"":
                    break
            if buf:
                raise ConnectionError("data after chunked body")
            break
        total += size
        if total > BODY_LIMIT:
            raise ConnectionError("response too large")
        block, buf = read_exact(sock, deadline, buf, size + 2)
        if not block.endswith(b"\r\n"):
            raise ConnectionError("bad chunk ending")
        sse_buf = take_events(sse_buf + block[:-2], call_id, token, state, status)
    if sse_buf or state["final"] is None:
        raise ResponseError(status)
    return state["final"]

def read_response(sock, deadline, call_id, token):
    status, fields, buf = read_headers(sock, deadline)
    if "transfer-encoding" in fields and "content-length" in fields:
        raise ConnectionError("conflicting framing")
    ctype = fields.get("content-type", "").split(";", 1)[0].strip().lower()
    if ctype == "text/event-stream":
        if fields.get("transfer-encoding", "").lower() != "chunked":
            raise ConnectionError("sse response is not chunked")
        payload = read_chunked(sock, deadline, buf, call_id, token, status)
        return status, payload
    if ctype != "application/json":
        raise ConnectionError("unsupported content type")
    if "transfer-encoding" in fields:
        raise ConnectionError("json response is chunked")
    lengths = re.findall(r"(?i)content-length\s*:\s*(\d+)", "\r\n".join(
        f"{name}: {value}" for name, value in fields.items()))
    if len(lengths) != 1:
        raise ConnectionError("bad content length")
    need = int(lengths[0])
    if need > BODY_LIMIT:
        raise ConnectionError("response too large")
    body, extra = read_exact(sock, deadline, buf, need)
    if extra:
        raise ConnectionError("data after body")
    try:
        payload = parse_json(body.decode("utf-8"))
    except (UnicodeError, ValueError):
        raise ResponseError(status)
    if not isinstance(payload, dict):
        raise ResponseError(status)
    return status, payload

def outcome_for(call_id, status, payload):
    has_result = "result" in payload
    has_error = "error" in payload
    if payload.get("jsonrpc") != "2.0" or has_result == has_error:
        return "invalid_response"
    if type(payload.get("id")) is not int or payload.get("id") != call_id:
        return "invalid_response"
    if has_error:
        return "protocol_error"
    result_body = payload["result"]
    if not isinstance(result_body, dict):
        return "invalid_response"
    if "isError" in result_body and type(result_body["isError"]) is not bool:
        return "invalid_response"
    if result_body.get("isError") is True:
        return "tool_error"
    if result_body.get("resultType") != "complete":
        return "invalid_response"
    if status != 200:
        return "http_error"
    return "success"

def close_sock(sock):
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass

class CancelledCall(Exception):
    pass

class Call:
    def __init__(self, call_id, deadline):
        self.call_id = call_id
        self.deadline = deadline
        self.sock = None
        self.cancelled = False
        self.done = False
        self.lock = threading.Lock()
        self.thread = None

    def attach(self, sock):
        with self.lock:
            self.sock = sock
            return not self.cancelled

    def finish(self):
        with self.lock:
            self.done = True
            self.sock = None
            return self.cancelled

    def cancel(self):
        with self.lock:
            if self.done:
                return False
            self.cancelled = True
            sock = self.sock
            self.sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            close_sock(sock)
        return True

def take_idle(idle, idle_lock):
    with idle_lock:
        if idle:
            return idle.pop()
    return None

def give_idle(idle, idle_lock, sock):
    with idle_lock:
        idle.append(sock)

def run_call(options, call, method, params, tool_name, token, idle, idle_lock):
    message = request(call.call_id, method, params, token=token)
    body = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8")
    lines = [
        "POST /mcp HTTP/1.1",
        f"Host: {options.host}:{options.port}",
        "Content-Type: application/json",
        "Accept: application/json, text/event-stream",
        f"MCP-Protocol-Version: {VERSION}",
        f"Mcp-Method: {method}",
    ]
    if tool_name is not None:
        lines.append(f"Mcp-Name: {tool_name}")
    lines.append(f"Content-Length: {len(body)}")
    packet = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body

    deadline = call.deadline
    sock = None
    pooled = False
    try:
        if call.cancelled:
            raise CancelledCall()
        sock = take_idle(idle, idle_lock)
        if sock is None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError()
            sock = socket.create_connection((options.host, options.port), timeout=left)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if not call.attach(sock):
            raise CancelledCall()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError()
        sock.settimeout(left)
        sock.sendall(packet)
        status, payload = read_response(sock, deadline, call.call_id, token)
        if call.finish():
            raise CancelledCall()
    except CancelledCall:
        emit("finished", id=call.call_id, outcome="cancelled")
    except TimeoutError:
        if call.cancelled:
            emit("finished", id=call.call_id, outcome="cancelled")
        else:
            emit("finished", id=call.call_id, outcome="timeout")
    except ResponseError as exc:
        if exc.status is None:
            emit("finished", id=call.call_id, outcome="invalid_response")
        else:
            emit(
                "finished",
                id=call.call_id,
                outcome="invalid_response",
                http_status=exc.status,
            )
    except (ValueError, UnicodeError) as exc:
        print(exc, file=sys.stderr)
        emit("finished", id=call.call_id, outcome="invalid_response")
    except OSError as exc:
        if call.cancelled:
            emit("finished", id=call.call_id, outcome="cancelled")
        else:
            print(exc, file=sys.stderr)
            emit("finished", id=call.call_id, outcome="network_error")
    else:
        emit(
            "finished",
            id=call.call_id,
            outcome=outcome_for(call.call_id, status, payload),
            http_status=status,
            response=payload,
        )
        give_idle(idle, idle_lock, sock)
        pooled = True
        sock = None
    finally:
        call.finish()
        if not pooled:
            close_sock(sock)

def start_call(options, active, active_lock, idle, idle_lock, call_id, method, params, tool_name, token):
    call = Call(call_id, time.monotonic() + options.timeout)

    def go():
        try:
            run_call(options, call, method, params, tool_name, token, idle, idle_lock)
        finally:
            with active_lock:
                active.pop(call_id, None)

    call.thread = threading.Thread(target=go, daemon=True)
    with active_lock:
        active[call_id] = call
    emit("started", id=call_id, method=method, token=token)
    call.thread.start()


def wait_for(active, active_lock):
    with active_lock:
        running = [call.thread for call in active.values() if call.thread is not None]
    for thread in running:
        thread.join()
    emit("idle")


def main():
    options = client_options()
    next_id = 1
    active = {}
    active_lock = threading.Lock()
    idle = []
    idle_lock = threading.Lock()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                command = parse_json(line)
            except ValueError as exc:
                emit("input_error", message=str(exc))
                continue
            if not isinstance(command, dict) or "op" not in command:
                emit("input_error", message="command needs an op")
                continue

            op = command["op"]
            if op == "wait":
                wait_for(active, active_lock)
                continue
            if op == "cancel":
                call_id = command.get("id")
                with active_lock:
                    call = active.get(call_id) if type(call_id) is int else None
                if call is None or not call.cancel():
                    emit("input_error", message="No cancellable call with that id")
                else:
                    emit("cancel_requested", id=call_id)
                continue
            if op == "discover":
                method, params, tool_name = "server/discover", {}, None
            elif op == "list":
                method, params, tool_name = "tools/list", {}, None
            elif op == "call":
                tool_name = command.get("name")
                arguments = command.get("arguments")
                if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                    emit("input_error", message="call needs a name and arguments object")
                    continue
                method = "tools/call"
                params = {"name": tool_name, "arguments": arguments}
            else:
                emit("input_error", message="Unknown op: " + str(op))
                continue

            with active_lock:
                busy = len(active) >= 8
            if busy:
                emit("input_error", message="Eight calls are already active; wait or cancel before starting another")
                continue

            call_id = next_id
            next_id += 1
            token = f"p{call_id}" if method == "tools/call" else None
            start_call(
                options, active, active_lock, idle, idle_lock,
                call_id, method, params, tool_name, token,
            )
    except KeyboardInterrupt:
        with active_lock:
            running = list(active.values())
        for call in running:
            call.cancel()
        return 130
    wait_for(active, active_lock)
    with idle_lock:
        leftover = list(idle)
        idle.clear()
    for sock in leftover:
        close_sock(sock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
