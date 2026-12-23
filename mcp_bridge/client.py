"""Use tools from external MCP servers through the official SDK client, as an agent tool backend."""

import asyncio
import shlex
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import ConnectionClosedError, MCPError, RequestTimeoutError

from agent.execution_manager import ToolBackend
from agent.models import ToolOutcome, ToolSpec
from mcp_bridge.schema_adapter import tool_spec_from_mcp, value_from_mcp_result

CLIENT_INFO = types.Implementation(name="agent-execution-platform", version="1.0.0")
Target = Union[str, StdioServerParameters, Any]


def parse_target(text: str) -> tuple:
    name, separator, location = text.partition("=")
    if not separator or not name or not location:
        raise ValueError("an MCP server must look like name=URL or name=stdio:command args")
    if location.startswith("stdio:"):
        parts = shlex.split(location[len("stdio:"):], posix=True)
        return name, StdioServerParameters(command=parts[0], args=parts[1:])
    return name, location

def connect_servers(entries: Sequence[str], timeout: float = 30.0, call_timeout: float = 300.0) -> List["McpToolBackend"]:
    backends = []
    try:
        for entry in entries:
            name, target = parse_target(entry)
            backends.append(McpToolBackend(name, target, connect_timeout=timeout, call_timeout=call_timeout))
    except BaseException:
        for backend in backends:
            backend.close()
        raise
    return backends


class McpToolBackend(ToolBackend):
    def __init__(self, name: str, target: Target, trust_annotations: bool = False, call_timeout: float = 300.0,
                 connect_timeout: float = 30.0, mode: str = "auto") -> None:
        self.name = name
        self.target = target
        self.trust_annotations = trust_annotations
        self.call_timeout = call_timeout
        self.mode = mode
        self.client: Optional[Client] = None
        self.protocol_version = ""
        self._specs: List[ToolSpec] = []
        self._ready = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name=f"mcp-{name}", daemon=True)
        self._thread.start()
        self._closing: Optional[asyncio.Event] = None
        self._connect_timeout = connect_timeout
        self._session = None
        self._reconnect_lock = threading.Lock()
        self._closed = False
        self._start_session()
        if not self._ready.wait(connect_timeout) or (self._session is not None and self._session.done()):
            problem = self._session.exception() if self._session is not None and self._session.done() else TimeoutError("MCP connect timed out")
            self.close()
            raise ConnectionError(f"could not connect to MCP server {name}: {type(problem).__name__}") from problem
        for spec in self._specs:
            spec.timeout = call_timeout

    def _start_session(self) -> None:
        self._ready.clear()
        self._session = asyncio.run_coroutine_threadsafe(self._hold_session(), self._loop)
        self._session.add_done_callback(lambda _done: self._ready.set())

    def specs(self) -> List[ToolSpec]:
        return list(self._specs)

    def refresh(self) -> List[ToolSpec]:
        if self.client is None:
            self.reconnect()
        if self.client is None:
            return list(self._specs)
        future = asyncio.run_coroutine_threadsafe(self._discover(self.client), self._loop)
        self._specs = future.result(self.call_timeout)
        for spec in self._specs:
            spec.timeout = self.call_timeout
        return list(self._specs)

    def reconnect(self) -> bool:
        with self._reconnect_lock:
            if self._closed or not self._loop.is_running():
                return False
            if self.client is not None and self._session is not None and not self._session.done():
                return True
            old = self._session
            if self._closing is not None:
                self._loop.call_soon_threadsafe(self._closing.set)
            if old is not None and not old.done():
                try:
                    old.result(timeout=5)
                except BaseException:
                    pass
            self._start_session()
            if not self._ready.wait(self._connect_timeout) or self.client is None:
                return False
            for spec in self._specs:
                spec.timeout = self.call_timeout
            return True

    async def invoke(self, spec, arguments, request_id, client_id, on_progress) -> ToolOutcome:
        if self.client is None:
            try:
                connected = await asyncio.to_thread(self.reconnect)
            except Exception:
                connected = False
            if not connected:
                return ToolOutcome("connection", error=f"MCP server {self.name} is not connected")
        caller = asyncio.get_running_loop()

        async def progress(done: float, total: Optional[float], message: Optional[str]) -> None:
            caller.call_soon_threadsafe(on_progress, int(done), None if total is None else int(total))

        started = time.perf_counter()
        future = asyncio.run_coroutine_threadsafe(self._call(spec.remote_name, arguments, progress), self._loop)
        try:
            outcome = await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise
        outcome.run_seconds = time.perf_counter() - started
        return outcome

    def close(self) -> None:
        self._closed = True
        if self._closing is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._closing.set)
        if self._session is not None and not self._session.done():
            try:
                self._session.result(timeout=5)
            except BaseException:
                self._session.cancel()
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        if not self._loop.is_running():
            self._loop.close()

    async def _hold_session(self) -> None:
        self._closing = asyncio.Event()
        try:
            async with Client(self.target, mode=self.mode, client_info=CLIENT_INFO,
                              read_timeout_seconds=self.call_timeout, keep_open_on_network_error=True) as client:
                self.client = client
                self.protocol_version = str(client.protocol_version or "")
                self._specs = await self._discover(client)
                self._ready.set()
                await self._closing.wait()
        finally:
            self.client = None

    async def _discover(self, client: Client) -> List[ToolSpec]:
        specs: List[ToolSpec] = []
        cursor: Optional[str] = None
        seen_cursors = set()
        while True:
            page = await client.list_tools(cursor=cursor)
            for tool in page.tools:
                wire = tool.model_dump(by_alias=True, exclude_none=True)
                if not isinstance(wire.get("name"), str) or not wire["name"]:
                    continue
                spec = tool_spec_from_mcp(wire, self.name, self.trust_annotations)
                if not isinstance(spec.input_schema, dict):
                    continue
                if any(existing.name == spec.name for existing in specs):
                    continue
                specs.append(spec)
            cursor = page.next_cursor
            if not cursor or cursor in seen_cursors:
                return specs
            seen_cursors.add(cursor)

    async def _call(self, remote_name: str, arguments: Dict[str, Any], progress: Any) -> ToolOutcome:
        if self.client is None:
            return ToolOutcome("connection", error=f"MCP server {self.name} is not connected")
        try:
            result = await self.client.call_tool(remote_name, arguments, progress_callback=progress)
        except (ConnectionClosedError, OSError) as problem:
            return ToolOutcome("connection", error=f"MCP server {self.name} disconnected: {problem}")
        except RequestTimeoutError:
            return ToolOutcome("timeout", error=f"MCP server {self.name} did not answer in time")
        except MCPError as problem:
            return ToolOutcome("protocol_error", error=f"MCP error {problem.code}: {problem.message}")
        except Exception as problem:
            return ToolOutcome("connection", error=f"MCP server {self.name} failed: {type(problem).__name__}")
        try:
            wire = result.model_dump(by_alias=True, exclude_none=True)
        except Exception:
            return ToolOutcome("protocol_error", error=f"MCP server {self.name} sent an unreadable result")
        if not isinstance(wire, dict) or not isinstance(wire.get("content", []), list):
            return ToolOutcome("protocol_error", error=f"MCP server {self.name} sent a malformed result")
        if result.is_error:
            texts = [item.get("text", "") for item in wire.get("content", []) if item.get("type") == "text"]
            return ToolOutcome("tool_error", error="\n".join(texts) or "tool reported an error")
        return ToolOutcome("success", value_from_mcp_result(wire))
