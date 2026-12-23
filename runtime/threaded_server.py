"""Thread-per-connection server that sends every tool call through the shared runtime."""

import asyncio
import logging
import os
import selectors
import socket
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from app_support import error

from runtime.bootstrap import (build_agent, build_runtime, check_agent_model, configure_logging,
                               install_stop_signals)
from runtime.config import ServerConfig
from runtime.engine import Execution, Outcome, Rejected, Runtime
from runtime.http import (END_OF_CHUNKS, STREAM_HEAD, HttpError, RequestHead, encode_chunk, http_error_response,
                          json_response, sse_event)
from runtime.protocol import CancelNotice, Reply, ToolCall, outcome_reply, parse_message, plan_request, progress_chunk
from runtime.streaming import ProgressChannel
from runtime.transport_sync import read_request

logger = logging.getLogger("runtime.threaded")


def ignore_progress(done: int, total: Optional[int] = None) -> None:
    return None

def reply_for(runtime: Runtime, execution: Execution, outcome: Outcome) -> Optional[Reply]:
    return outcome_reply(execution.call, outcome.kind, outcome.value, outcome.message, runtime.timing(execution))

def stream_result(outcome: Outcome) -> str:
    if outcome.kind == "success":
        return "completed"
    return "cancelled" if outcome.kind in ("cancelled", "abandoned") else "failed"


class DisconnectMonitor:
    # Windows select() handles at most 512 sockets, so busier servers skip watching extra calls
    limit = 500 if sys.platform == "win32" else 100000

    def __init__(self) -> None:
        self._selector = selectors.DefaultSelector()
        self._wake_receive, self._wake_send = socket.socketpair()
        self._wake_receive.setblocking(False)
        self._wake_send.setblocking(False)
        self._selector.register(self._wake_receive, selectors.EVENT_READ)
        self._changes: List[Tuple[str, socket.socket, Optional[Callable[[], None]], threading.Event]] = []
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="disconnect-monitor")
        self._thread.start()

    def watch(self, sock: socket.socket, on_disconnect: Callable[[], None]) -> None:
        self._change("add", sock, on_disconnect)

    def unwatch(self, sock: socket.socket) -> None:
        self._change("remove", sock, None)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._wake()
        self._thread.join(timeout=2)

    def _change(self, action: str, sock: socket.socket, callback: Optional[Callable[[], None]]) -> None:
        applied = threading.Event()
        with self._lock:
            if self._closed:
                return
            self._changes.append((action, sock, callback, applied))
        self._wake()
        applied.wait(timeout=2)

    def _wake(self) -> None:
        try:
            self._wake_send.send(b"x")
        except OSError:
            pass

    def _run(self) -> None:
        while True:
            with self._lock:
                changes, self._changes = self._changes, []
                closed = self._closed
            for action, sock, callback, applied in changes:
                self._apply(action, sock, callback)
                applied.set()
            if closed:
                break
            try:
                events = self._selector.select()
            except (OSError, ValueError):
                self._drop_closed_sockets()
                continue
            for key, _mask in events:
                if key.fileobj is self._wake_receive:
                    self._drain_wakeups()
                else:
                    self._check(key.fileobj, key.data)
        self._selector.close()
        self._wake_receive.close()
        self._wake_send.close()

    def _apply(self, action: str, sock: socket.socket, callback: Optional[Callable[[], None]]) -> None:
        try:
            if action == "remove":
                self._selector.unregister(sock)
            elif len(self._selector.get_map()) <= self.limit:
                self._selector.register(sock, selectors.EVENT_READ, callback)
        except (KeyError, ValueError, OSError):
            pass

    def _check(self, sock: socket.socket, callback: Callable[[], None]) -> None:
        try:
            peeked = sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return
        except OSError:
            peeked = b""
        self._apply("remove", sock, None)
        if not peeked:
            try:
                callback()
            except Exception:
                logger.exception("disconnect callback failed")

    def _drain_wakeups(self) -> None:
        try:
            while self._wake_receive.recv(4096):
                pass
        except OSError:
            pass

    def _drop_closed_sockets(self) -> None:
        for key in list(self._selector.get_map().values()):
            if key.fileobj is not self._wake_receive and key.fileobj.fileno() == -1:
                self._apply("remove", key.fileobj, None)


class ThreadedServer:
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
        self._listener: Optional[socket.socket] = None
        self._stopping = threading.Event()
        self._connections: Set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._busy = 0
        self._monitor = DisconnectMonitor()

    def bind(self) -> int:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.config.host, self.config.port))
        listener.listen(128)
        listener.settimeout(0.2)
        self._listener = listener
        self.port = listener.getsockname()[1]
        return self.port

    def serve_forever(self) -> None:
        while not self._stopping.is_set():
            try:
                client, _address = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stopping.is_set():
                    return
                raise
            self._accept(client)

    def shutdown(self, grace: Optional[float] = None) -> None:
        if self._stopping.is_set():
            return
        self._stopping.set()
        if self._listener is not None:
            self._listener.close()
        if self.agent is not None:
            self.agent.close()
        self.stuck_calls = self.runtime.shutdown(grace)
        replies_due = time.monotonic() + 1.0
        while self._busy_count() and time.monotonic() < replies_due:
            time.sleep(0.02)
        with self._connections_lock:
            open_sockets = list(self._connections)
        for sock in open_sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._monitor.close()

    def _accept(self, client: socket.socket) -> None:
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self._connections_lock:
            full = len(self._connections) >= self.config.max_connections
            if not full:
                self._connections.add(client)
        if full:
            self.runtime.metrics.connection_rejected()
            client.settimeout(1)
            self._send(client, json_response(503, "Service Unavailable", error(None, -32000, "too many connections"), close=True))
            client.close()
            return
        threading.Thread(target=self._run_connection, args=(client,), daemon=True).start()

    def _run_connection(self, sock: socket.socket) -> None:
        connection_id = "connection-" + uuid.uuid4().hex[:12]
        self.runtime.metrics.connection_opened()
        try:
            self._serve(sock, connection_id)
        except Exception:
            logger.exception("connection handler failed")
        finally:
            with self._connections_lock:
                self._connections.discard(sock)
            self.runtime.metrics.connection_closed()
            sock.close()

    def _serve(self, sock: socket.socket, connection_id: str) -> None:
        pending = b""
        while not self._stopping.is_set():
            sock.settimeout(self.config.idle_timeout)
            try:
                incoming = read_request(sock, pending, self.agent_api is not None)
            except HttpError as problem:
                sock.settimeout(self.config.write_timeout)
                self._send(sock, http_error_response(problem))
                return
            except OSError:
                return
            if incoming is None or self._stopping.is_set():
                return
            head, body, pending = incoming
            sock.settimeout(self.config.write_timeout)
            self.runtime.metrics.http_request()
            client_id = head.headers.get("x-client-id") or connection_id
            self._change_busy(1)
            try:
                if head.path == "/mcp":
                    keep_open = self._handle(sock, head.headers, body, client_id)
                else:
                    keep_open = self._handle_agent(sock, head, body, client_id)
            finally:
                self._change_busy(-1)
            if not keep_open:
                return

    def _handle_agent(self, sock: socket.socket, head: RequestHead, body: bytes, client_id: str) -> bool:
        async def write(data: bytes) -> None:
            sock.sendall(data)

        try:
            return asyncio.run(self.agent_api.handle(head, body, client_id, write,
                                                     lambda on_disconnect: self._monitor.watch(sock, on_disconnect)))
        except OSError:
            return False
        finally:
            self._monitor.unwatch(sock)

    def _change_busy(self, amount: int) -> None:
        with self._connections_lock:
            self._busy += amount

    def _busy_count(self) -> int:
        with self._connections_lock:
            return self._busy

    def _handle(self, sock: socket.socket, headers: Dict[str, str], body: bytes, client_id: str) -> bool:
        message = parse_message(body)
        if isinstance(message, Reply):
            return self._send_reply(sock, message)
        plan = plan_request(message, headers, self.runtime.tools, self.config.api_key)
        if isinstance(plan, Reply):
            return self._send_reply(sock, plan)
        if isinstance(plan, CancelNotice):
            self.runtime.cancel_by_client(client_id, plan.request_id)
            return self._send_reply(sock, Reply(202, "Accepted", None))
        return self._run_tool(sock, plan, client_id)

    def _run_tool(self, sock: socket.socket, call: ToolCall, client_id: str) -> bool:
        try:
            execution = self.runtime.admit(call, client_id)
        except Rejected as problem:
            return self._send_reply(sock, outcome_reply(call, "rejected", message=str(problem)))
        self._monitor.watch(sock, lambda: self.runtime.cancel(execution, "disconnected"))
        try:
            outcome = self.runtime.wait_for_grant(execution)
            if outcome is None and call.streaming:
                return self._stream(sock, execution)
            if outcome is None:
                outcome = self.runtime.start(execution, ignore_progress)
            if outcome is None:
                outcome = self.runtime.wait_for_result(execution)
            reply = reply_for(self.runtime, execution, outcome)
            return reply is not None and self._send_reply(sock, reply)
        finally:
            self._monitor.unwatch(sock)

    def _stream(self, sock: socket.socket, execution: Execution) -> bool:
        channel = ProgressChannel(self.config.stream_buffer)
        outcome = self.runtime.start(execution, channel.publish)
        if outcome is not None:
            reply = reply_for(self.runtime, execution, outcome)
            return reply is not None and self._send_reply(sock, reply)
        execution.future.add_done_callback(lambda _done: channel.notify())
        execution.on_stop(channel.notify)
        metrics = self.runtime.metrics
        metrics.stream_started()
        outcome = Outcome("abandoned")
        try:
            sock.sendall(STREAM_HEAD)
            outcome = self._pump_progress(sock, execution, channel)
            channel.close()
            if outcome.kind == "abandoned":
                return False
            if outcome.kind not in ("cancelled", "timeout"):
                self._flush_progress(sock, execution.call, channel)
            final = reply_for(self.runtime, execution, outcome)
            sock.sendall(encode_chunk(sse_event(final.payload)) + END_OF_CHUNKS)
            return True
        except OSError:
            self.runtime.cancel(execution, "disconnected")
            outcome = Outcome("abandoned")
            return False
        finally:
            channel.close()
            metrics.stream_finished(stream_result(outcome), channel.coalesced, channel.peak)

    def _pump_progress(self, sock: socket.socket, execution: Execution, channel: ProgressChannel) -> Outcome:
        deadline = time.monotonic() + self.runtime.execution_budget(execution)
        while not execution.future.done() and execution.record.stop_reason is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            channel.wait(remaining)
            if execution.record.stop_reason is not None:
                break
            self._flush_progress(sock, execution.call, channel)
        return self.runtime.after_wait(execution)

    def _flush_progress(self, sock: socket.socket, call: ToolCall, channel: ProgressChannel) -> None:
        items = channel.drain()
        if items:
            sock.sendall(progress_chunk(call.progress_token, items))
            self.runtime.metrics.progress_sent(len(items))

    def _send_reply(self, sock: socket.socket, reply: Reply) -> bool:
        return self._send(sock, json_response(reply.status, reply.reason, reply.payload))

    def _send(self, sock: socket.socket, data: bytes) -> bool:
        try:
            sock.sendall(data)
        except OSError:
            return False
        return True

def run_threaded_server(config: ServerConfig) -> int:
    configure_logging(config.log_level)
    if not check_agent_model(config):
        return 2
    install_stop_signals()
    runtime = build_runtime(config)
    server = ThreadedServer(config, runtime, build_agent(config, runtime))
    server.bind()
    logger.info("threaded server listening on %s:%s", config.host, server.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    if server.stuck_calls:
        logging.shutdown()
        os._exit(0)
    return 0
