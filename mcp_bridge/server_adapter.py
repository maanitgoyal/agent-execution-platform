"""Expose the runtime's registry through the official MCP Python SDK. Every call still runs through the runtime."""

import asyncio
import uuid
from typing import Any, Mapping, Optional

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import MCPError

from mcp_bridge.schema_adapter import mcp_result, mcp_tool_from_def
from runtime.async_calls import run_call
from runtime.engine import Runtime
from runtime.protocol import ToolCall
from runtime.schema import validate_arguments

SERVER_NAME = "concurrent-tool-runtime"
INSTRUCTIONS = "Tools run on a concurrent runtime with per-tool limits, deadlines, cancellation and progress."


class ProgressRelay:
    def __init__(self, session: Any, loop: asyncio.AbstractEventLoop) -> None:
        self.session = session
        self.loop = loop
        self.latest: Optional[tuple] = None
        self.sender: Optional[asyncio.Task] = None
        self.closed = False

    def report(self, done: int, total: Optional[int] = None) -> None:
        self.loop.call_soon_threadsafe(self._queue, done, total)

    def _queue(self, done: int, total: Optional[int]) -> None:
        if self.closed:
            return
        self.latest = (done, total)
        if self.sender is None or self.sender.done():
            self.sender = asyncio.ensure_future(self._send())

    async def _send(self) -> None:
        while self.latest is not None and not self.closed:
            done, total = self.latest
            self.latest = None
            await self.session.report_progress(float(done), None if total is None else float(total))

    async def close(self) -> None:
        self.closed = True
        if self.sender is not None and not self.sender.done():
            await asyncio.wait({self.sender}, timeout=1.0)


class RuntimeMcpServer:
    def __init__(self, runtime: Runtime, page_size: int = 50) -> None:
        self.runtime = runtime
        self.page_size = page_size

    def build(self) -> Server:
        return Server(
            SERVER_NAME,
            version="1.0.0",
            instructions=INSTRUCTIONS,
            get_tool_input_schema=self.input_schema,
            on_list_tools=self.list_tools,
            on_call_tool=self.call_tool,
        )

    def input_schema(self, name: str) -> Optional[Mapping[str, Any]]:
        return self.runtime.tools.get(name).input_schema if name in self.runtime.tools.names() else None

    async def list_tools(self, ctx: Any, params: Optional[types.PaginatedRequestParams]) -> types.ListToolsResult:
        names = self.runtime.tools.names()
        start = self.cursor_offset(params.cursor if params else None, len(names))
        page = names[start:start + self.page_size]
        tools = [types.Tool.model_validate(mcp_tool_from_def(self.runtime.tools.get(name))) for name in page]
        more = start + self.page_size < len(names)
        return types.ListToolsResult(tools=tools, next_cursor=str(start + self.page_size) if more else None)

    async def call_tool(self, ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in self.runtime.tools.names():
            raise MCPError(types.INVALID_PARAMS, f"Unknown tool: {params.name}")
        tool = self.runtime.tools.get(params.name)
        arguments = dict(params.arguments or {})
        try:
            validate_arguments(tool.input_schema, arguments)
        except ValueError as problem:
            return types.CallToolResult.model_validate(mcp_result(False, message=f"invalid arguments: {problem}"))
        relay = ProgressRelay(ctx.session, asyncio.get_running_loop())
        call = ToolCall(f"mcp-{uuid.uuid4().hex[:12]}", tool, arguments, None)
        try:
            _execution, outcome = await run_call(self.runtime, call, self.client_id(ctx), relay.report)
        finally:
            await relay.close()
        if outcome.kind == "success":
            return types.CallToolResult.model_validate(mcp_result(True, outcome.value))
        return types.CallToolResult.model_validate(mcp_result(False, message=f"{outcome.kind}: {outcome.message}"))

    @staticmethod
    def cursor_offset(cursor: Optional[str], total: int) -> int:
        if cursor is None:
            return 0
        if not cursor.isdigit() or int(cursor) > total:
            raise MCPError(types.INVALID_PARAMS, "invalid cursor")
        return int(cursor)

    @staticmethod
    def client_id(ctx: Any) -> str:
        request = getattr(ctx, "request", None)
        client = getattr(request, "client", None)
        return f"mcp:{client.host}" if client is not None else "mcp:stdio"
