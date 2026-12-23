"""Shared test helpers: in-process servers on temporary ports and a raw HTTP client."""

import asyncio
import json
import socket
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from app_support import request

from runtime.async_server import AsyncServer
from runtime.config import ServerConfig
from runtime.engine import Runtime
from runtime.threaded_server import ThreadedServer
from tools import build_registry


def make_config(**overrides: Any) -> ServerConfig:
    base = ServerConfig(
        port=0,
        analysis_delay=0.02,
        tool_set="full",
        process_workers=2,
        idle_timeout=10.0,
        write_timeout=5.0,
        queue_timeout=10.0,
    )
    return replace(base, **overrides)

def make_runtime(config: ServerConfig, warm: bool = False) -> Runtime:
    runtime = Runtime(config, build_registry(config.tool_set, config.plugins))
    if warm:
        runtime.executor.warm_up()
    return runtime

def wait_until(condition, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval)
    return condition()


class RunningServer:
    def __init__(self, kind: str, config: ServerConfig, warm: bool = False, agent_factory: Any = None) -> None:
        self.kind = kind
        self.config = config
        self.runtime = make_runtime(config, warm)
        self.agent = agent_factory(self.runtime) if agent_factory is not None else None
        self.port = 0
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._server: Any = None

    def start(self) -> "RunningServer":
        if self.kind == "threaded":
            self._server = ThreadedServer(self.config, self.runtime, self.agent)
            self.port = self._server.bind()
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            return self
        ready = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run_async(ready)), daemon=True)
        self._thread.start()
        if not ready.wait(10):
            raise RuntimeError("async server did not start")
        return self

    async def _run_async(self, ready: threading.Event) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._server = AsyncServer(self.config, self.runtime, self.agent)
        self.port = await self._server.start()
        ready.set()
        await self._stop_event.wait()
        await self._server.shutdown(1.0)

    def stop(self) -> None:
        if self.kind == "threaded":
            self._server.shutdown(1.0)
        else:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(10)


@dataclass
class Response:
    status: int
    headers: Dict[str, str]
    payload: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    chunk_count: int = 0

    @property
    def final(self) -> Dict[str, Any]:
        return self.payload if self.payload is not None else self.events[-1]

    @property
    def progress(self) -> List[Dict[str, Any]]:
        return [event for event in self.events if event.get("method") == "notifications/progress"]

    @property
    def tool_text(self) -> str:
        return self.final["result"]["content"][0]["text"]


class Client:
    def __init__(self, port: int, timeout: float = 15.0, headers: Optional[Dict[str, str]] = None) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.port = port
        self.headers = headers or {}
        self.buffer = b""

    def close(self) -> None:
        self.sock.close()

    def send_body(self, body: bytes, headers: Optional[Dict[str, str]] = None) -> None:
        lines = ["POST /mcp HTTP/1.1", f"Host: 127.0.0.1:{self.port}", "Content-Type: application/json"]
        for name, value in {**self.headers, **(headers or {})}.items():
            lines.append(f"{name}: {value}")
        lines.append(f"Content-Length: {len(body)}")
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body)

    def send(self, method: str, params: Optional[Dict[str, Any]] = None, token: Any = None,
             request_id: int = 1, headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(request(request_id, method, params or {}, token)).encode("utf-8")
        self.send_body(body, headers)

    def call(self, name: str, arguments: Dict[str, Any], token: Any = None, request_id: int = 1,
             headers: Optional[Dict[str, str]] = None) -> Response:
        self.send("tools/call", {"name": name, "arguments": arguments}, token, request_id, headers)
        return self.read_response()

    def rpc(self, method: str, request_id: int = 1, headers: Optional[Dict[str, str]] = None) -> Response:
        self.send(method, {}, None, request_id, headers)
        return self.read_response()

    def _fill(self) -> None:
        data = self.sock.recv(65536)
        if not data:
            raise ConnectionError("server closed the connection")
        self.buffer += data

    def _take_line(self) -> bytes:
        while b"\r\n" not in self.buffer:
            self._fill()
        line, self.buffer = self.buffer.split(b"\r\n", 1)
        return line

    def _take(self, count: int) -> bytes:
        while len(self.buffer) < count:
            self._fill()
        data, self.buffer = self.buffer[:count], self.buffer[count:]
        return data

    def read_head(self) -> Response:
        while b"\r\n\r\n" not in self.buffer:
            self._fill()
        head, self.buffer = self.buffer.split(b"\r\n\r\n", 1)
        lines = head.decode("iso-8859-1").split("\r\n")
        status = int(lines[0].split(" ", 2)[1])
        headers = {}
        for line in lines[1:]:
            name, _, value = line.partition(":")
            headers[name.strip().lower()] = value.strip()
        return Response(status, headers)

    def read_response(self, on_progress=None) -> Response:
        response = self.read_head()
        if "content-length" in response.headers:
            raw = self._take(int(response.headers["content-length"]))
            response.payload = json.loads(raw) if raw else None
            return response
        pending = b""
        while True:
            size = int(self._take_line().split(b";")[0], 16)
            if size == 0:
                self._take_line()
                return response
            pending += self._take(size)
            self._take(2)
            response.chunk_count += 1
            while b"\n\n" in pending:
                raw, pending = pending.split(b"\n\n", 1)
                event = json.loads(raw[len(b"data: "):])
                response.events.append(event)
                if on_progress is not None and event.get("method") == "notifications/progress":
                    on_progress(event)

    def closed_by_server(self, timeout: float = 3.0) -> bool:
        self.sock.settimeout(timeout)
        try:
            while True:
                data = self.sock.recv(65536)
                if not data:
                    return True
        except socket.timeout:
            return False
        except OSError:
            return True
