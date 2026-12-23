"""Asyncio server that shares the runtime, scheduler and executor with the threaded server."""

import asyncio
import logging
import os
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from app_support import error

from runtime.async_calls import ignore_progress, stop_waiter, track, wait_for_grant, wait_for_result
from runtime.bootstrap import (build_agent, build_runtime, check_agent_model, configure_logging,
                               install_stop_signals)
from runtime.config import ServerConfig
from runtime.engine import Execution, Outcome, Rejected, Runtime
from runtime.http import END_OF_CHUNKS, STREAM_HEAD, HttpError, RequestHead, encode_chunk, find_head, http_error_response, json_response, sse_event
from runtime.protocol import CancelNotice, Reply, ToolCall, outcome_reply, parse_message, plan_request, progress_chunk
from runtime.streaming import ProgressChannel

logger = logging.getLogger("runtime.async")


def reply_for(runtime: Runtime, execution: Execution, outcome: Outcome) -> Optional[Reply]:
    return outcome_reply(execution.call, outcome.kind, outcome.value, outcome.message, runtime.timing(execution))

def stream_result(outcome: Outcome) -> str:
    if outcome.kind == "success":
        return "completed"
    return "cancelled" if outcome.kind in ("cancelled", "abandoned") else "failed"


class ReadWatcher:
    def __init__(self, reader: asyncio.StreamReader, on_disconnect: Callable[[], None]) -> None:
        self._reader = reader
        self._on_disconnect = on_disconnect
        self.extra = b""
        self._task = asyncio.ensure_future(self._watch())

    async def _watch(self) -> None:
        try:
            data = await self._reader.read(65536)
        except (OSError, ValueError):
            data = b""
        if data:
            self.extra = data
            return
        self._on_disconnect()

    async def stop(self) -> bytes:
        if not self._task.done():
            self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        return self.extra


class AsyncServer:
    def __init__(self, config: ServerConfig, runtime: Runtime, agent: Any = None) -> None:
        self.config = config
        self.runtime = runtime
        self.agent = agent
        self.agent_api = None
        if agent is not None:
            from agent.http_api import AgentHttp
            self.agent_api = AgentHttp(agent, config.api_key, config)
        self.port = config.port
        self.stuck_calls = 0
        self._server: Optional[asyncio.AbstractServer] = None
        self._writers: Set[asyncio.StreamWriter] = set()
        self._busy: Set[asyncio.Task] = set()
        self._stopping = False

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._on_connection, self.config.host, self.config.port, backlog=128)
        self.port = self._server.sockets[0].getsockname()[1]
        return self.port

    async def serve_forever(self) -> None:
        await self._server.serve_forever()

    async def shutdown(self, grace: Optional[float] = None) -> None:
        if self._stopping:
            return
        self._stopping = True
        if self._server is not None:
            self._server.close()
        loop = asyncio.get_running_loop()
        if self.agent is not None:
            await loop.run_in_executor(None, self.agent.close)
        self.stuck_calls = await loop.run_in_executor(None, self.runtime.shutdown, grace)
        if self._busy:
            await asyncio.wait(set(self._busy), timeout=1.0)
        for writer in list(self._writers):
            writer.close()

    async def _on_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._stopping or len(self._writers) >= self.config.max_connections:
            self.runtime.metrics.connection_rejected()
            await self._send(writer, json_response(503, "Service Unavailable", error(None, -32000, "too many connections"), close=True))
            writer.close()
            return
        self._writers.add(writer)
        self.runtime.metrics.connection_opened()
        try:
            await self._serve(reader, writer, "connection-" + uuid.uuid4().hex[:12])
        except (OSError, asyncio.IncompleteReadError):
            pass
        except Exception:
            logger.exception("connection handler failed")
        finally:
            self._writers.discard(writer)
            self.runtime.metrics.connection_closed()
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, connection_id: str) -> None:
        pending = b""
        while not self._stopping:
            try:
                incoming = await self._read_request(reader, pending)
            except HttpError as problem:
                await self._send(writer, http_error_response(problem))
                return
            except (OSError, asyncio.IncompleteReadError):
                return
            if incoming is None or self._stopping:
                return
            head, body, pending = incoming
            self.runtime.metrics.http_request()
            client_id = head.headers.get("x-client-id") or connection_id
            task = asyncio.current_task()
            self._busy.add(task)
            try:
                if head.path == "/mcp":
                    keep_open, extra = await self._handle(reader, writer, head.headers, body, client_id)
                else:
                    keep_open, extra = await self._handle_agent(reader, writer, head, body, client_id)
            finally:
                self._busy.discard(task)
            pending += extra
            if not keep_open:
                return

    async def _handle_agent(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, head: RequestHead, body: bytes, client_id: str
    ) -> Tuple[bool, bytes]:
        listeners: List[Callable[[], None]] = []

        def disconnected() -> None:
            for listener in listeners:
                listener()

        watcher = ReadWatcher(reader, disconnected)
        try:
            keep_open = await self.agent_api.handle(head, body, client_id, lambda data: self._write(writer, data),
                                                    listeners.append)
        except (OSError, asyncio.TimeoutError):
            keep_open = False
        finally:
            extra = await watcher.stop()
        return keep_open, extra

    async def _read_request(self, reader: asyncio.StreamReader, pending: bytes) -> Optional[Tuple[RequestHead, bytes, bytes]]:
        agent_routes = self.agent_api is not None
        buffer = pending
        found = find_head(buffer, agent_routes)
        while found is None:
            data = await asyncio.wait_for(reader.read(65536), self.config.idle_timeout)
            if not data:
                if buffer:
                    raise ConnectionError("connection closed inside request headers")
                return None
            buffer += data
            found = find_head(buffer, agent_routes)
        head, rest = found
        while len(rest) < head.content_length:
            data = await asyncio.wait_for(reader.read(65536), self.config.idle_timeout)
            if not data:
                raise ConnectionError("connection closed inside request body")
            rest += data
        return head, rest[:head.content_length], rest[head.content_length:]

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, headers: Dict[str, str], body: bytes, client_id: str
    ) -> Tuple[bool, bytes]:
        message = parse_message(body)
        if isinstance(message, Reply):
            return await self._send_reply(writer, message), b""
        plan = plan_request(message, headers, self.runtime.tools, self.config.api_key)
        if isinstance(plan, Reply):
            return await self._send_reply(writer, plan), b""
        if isinstance(plan, CancelNotice):
            self.runtime.cancel_by_client(client_id, plan.request_id)
            return await self._send_reply(writer, Reply(202, "Accepted", None)), b""
        return await self._run_tool(reader, writer, plan, client_id)

    async def _run_tool(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, call: ToolCall, client_id: str
    ) -> Tuple[bool, bytes]:
        try:
            execution = self.runtime.admit(call, client_id)
        except Rejected as problem:
            reply = outcome_reply(call, "rejected", message=str(problem))
            return await self._send_reply(writer, reply), b""
        watcher = ReadWatcher(reader, lambda: self.runtime.cancel(execution, "disconnected"))
        try:
            outcome = await wait_for_grant(self.runtime, execution)
            if outcome is None and call.streaming:
                keep_open = await self._stream(writer, execution)
            else:
                if outcome is None:
                    outcome = self.runtime.start(execution, ignore_progress, asyncio.get_running_loop())
                if outcome is None:
                    outcome = await wait_for_result(self.runtime, execution)
                reply = reply_for(self.runtime, execution, outcome)
                keep_open = reply is not None and await self._send_reply(writer, reply)
        finally:
            extra = await watcher.stop()
        return keep_open, extra

    async def _stream(self, writer: asyncio.StreamWriter, execution: Execution) -> bool:
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()

        def wake() -> None:
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:
                pass

        channel = ProgressChannel(self.config.stream_buffer, on_ready=wake)
        outcome = self.runtime.start(execution, channel.publish, loop)
        if outcome is not None:
            reply = reply_for(self.runtime, execution, outcome)
            return reply is not None and await self._send_reply(writer, reply)
        metrics = self.runtime.metrics
        metrics.stream_started()
        outcome = Outcome("abandoned")
        try:
            await self._write(writer, STREAM_HEAD)
            outcome = await self._pump_progress(writer, execution, channel, ready)
            channel.close()
            if outcome.kind == "abandoned":
                return False
            if outcome.kind not in ("cancelled", "timeout"):
                await self._flush_progress(writer, execution.call, channel)
            final = reply_for(self.runtime, execution, outcome)
            await self._write(writer, encode_chunk(sse_event(final.payload)) + END_OF_CHUNKS)
            return True
        except (OSError, asyncio.TimeoutError):
            self.runtime.cancel(execution, "disconnected")
            outcome = Outcome("abandoned")
            return False
        finally:
            channel.close()
            metrics.stream_finished(stream_result(outcome), channel.coalesced, channel.peak)

    async def _pump_progress(
        self, writer: asyncio.StreamWriter, execution: Execution, channel: ProgressChannel, ready: asyncio.Event
    ) -> Outcome:
        loop = asyncio.get_running_loop()
        finished = track(execution.future)
        stopped = stop_waiter(execution)
        deadline = loop.time() + self.runtime.execution_budget(execution)
        try:
            while not finished.done() and not stopped.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                ready.clear()
                await self._flush_progress(writer, execution.call, channel)
                if finished.done() or stopped.done():
                    break
                waiter = asyncio.ensure_future(ready.wait())
                await asyncio.wait({waiter, finished, stopped}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                if not waiter.done():
                    waiter.cancel()
        finally:
            if not stopped.done():
                stopped.cancel()
        return self.runtime.after_wait(execution)

    async def _flush_progress(self, writer: asyncio.StreamWriter, call: ToolCall, channel: ProgressChannel) -> None:
        items = channel.drain()
        if items:
            await self._write(writer, progress_chunk(call.progress_token, items))
            self.runtime.metrics.progress_sent(len(items))

    async def _write(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(data)
        await asyncio.wait_for(writer.drain(), self.config.write_timeout)

    async def _send_reply(self, writer: asyncio.StreamWriter, reply: Reply) -> bool:
        return await self._send(writer, json_response(reply.status, reply.reason, reply.payload))

    async def _send(self, writer: asyncio.StreamWriter, data: bytes) -> bool:
        try:
            await self._write(writer, data)
        except (OSError, asyncio.TimeoutError):
            return False
        return True

def run_async_server(config: ServerConfig) -> int:
    configure_logging(config.log_level)
    if not check_agent_model(config):
        return 2
    install_stop_signals()
    runtime = build_runtime(config)
    server = AsyncServer(config, runtime, build_agent(config, runtime))

    async def main() -> None:
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        install_stop_signals(lambda *_: loop.call_soon_threadsafe(stop.set), ("SIGTERM", "SIGBREAK", "SIGINT"))
        await server.start()
        logger.info("async server listening on %s:%s", config.host, server.port)
        try:
            await stop.wait()
        finally:
            await server.shutdown()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    if server.stuck_calls:
        logging.shutdown()
        os._exit(0)
    return 0
