"""Asyncio load generator: many virtual clients on persistent connections."""

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from runtime.metrics import summarise

VERSION = "2026-07-28"
TIMING = "io.runtime/timing"
KINDS = ("io", "cpu", "stream", "fail", "timeout", "queue_timeout", "explicit_cancel", "disconnect")


@dataclass
class LoadSettings:
    host: str
    port: int
    clients: int
    requests_per_client: int
    mix: Dict[str, float]
    io_latency_ms: int = 20
    cpu_iterations: int = 20000
    stream_events: int = 10
    stream_interval_ms: int = 10
    slow_read_ms: float = 0.0
    timeout_seconds: float = 5.0
    exclusive_hold_ms: int = 400
    cancel_after_ms: int = 50
    client_timeout: float = 30.0
    seed: int = 1
    api_key: str = ""


@dataclass
class Sample:
    kind: str
    outcome: str
    latency: float
    queue_ms: Optional[float] = None
    run_ms: Optional[float] = None


@dataclass
class LoadResult:
    samples: List[Sample] = field(default_factory=list)
    wall_seconds: float = 0.0


class Disconnect(Exception):
    pass


def build_call(kind: str, settings: LoadSettings, rng: random.Random) -> Tuple[str, Dict[str, Any], bool]:
    if kind == "io":
        return "query_database", {"record_id": rng.randint(1, 100000), "latency_ms": settings.io_latency_ms}, False
    if kind == "cpu":
        return "hash_benchmark", {"iterations": settings.cpu_iterations}, False
    if kind == "stream":
        return "simulate_slow_consumer", {"events": settings.stream_events, "interval_ms": settings.stream_interval_ms}, True
    if kind == "fail":
        return "simulate_failure", {}, False
    if kind in ("timeout", "explicit_cancel"):
        return "simulate_timeout", {"seconds": settings.timeout_seconds}, False
    if kind == "queue_timeout":
        return "exclusive_task", {"hold_ms": settings.exclusive_hold_ms}, False
    return "simulate_slow_consumer", {"events": 100, "interval_ms": 50}, True

def http_request(body: bytes, client_name: str, settings: LoadSettings) -> bytes:
    lines = [
        "POST /mcp HTTP/1.1",
        f"Host: {settings.host}:{settings.port}",
        "Content-Type: application/json",
        f"X-Client-Id: {client_name}",
        f"Content-Length: {len(body)}",
    ]
    if settings.api_key:
        lines.append(f"X-API-Key: {settings.api_key}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body

def encode_request(request_id: int, name: str, arguments: Dict[str, Any], stream: bool,
                   client_name: str, settings: LoadSettings) -> bytes:
    meta: Dict[str, Any] = {"io.modelcontextprotocol/protocolVersion": VERSION, TIMING: True}
    if stream:
        meta["progressToken"] = f"{client_name}-{request_id}"
    body = json.dumps({
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments, "_meta": meta},
    }).encode("utf-8")
    return http_request(body, client_name, settings)

def encode_cancel(request_id: int, client_name: str, settings: LoadSettings) -> bytes:
    body = json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": request_id}})
    return http_request(body.encode("utf-8"), client_name, settings)

async def read_head(reader: asyncio.StreamReader) -> Tuple[int, Dict[str, str]]:
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return int(lines[0].split(" ", 2)[1]), headers

async def read_response(reader: asyncio.StreamReader, kind: str, slow_read: float) -> Tuple[int, Dict[str, Any]]:
    status, headers = await read_head(reader)
    if "content-length" in headers:
        raw = await reader.readexactly(int(headers["content-length"]))
        return status, json.loads(raw) if raw else {}
    pending = b""
    final: Dict[str, Any] = {}
    while True:
        size = int((await reader.readuntil(b"\r\n")).split(b";")[0], 16)
        if size == 0:
            await reader.readuntil(b"\r\n")
            return status, final
        pending += (await reader.readexactly(size + 2))[:-2]
        while b"\n\n" in pending:
            raw, pending = pending.split(b"\n\n", 1)
            message = json.loads(raw[len(b"data: "):])
            if message.get("method") != "notifications/progress":
                final = message
                continue
            if kind == "disconnect":
                raise Disconnect()
            if slow_read:
                await asyncio.sleep(slow_read)

def classify(status: int, payload: Dict[str, Any]) -> str:
    if status == 503:
        code = payload.get("error", {}).get("code")
        return "queue_timeout" if code == -32002 else "rejected"
    if "error" in payload or "result" not in payload:
        return "protocol_error"
    result = payload["result"]
    if not result.get("isError"):
        return "success"
    text = result["content"][0]["text"]
    if "timed out" in text:
        return "timeout"
    if text == "request cancelled":
        return "cancelled"
    return "tool_error"

def server_timing(payload: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    meta = payload.get("result", {}).get("_meta", {}).get(TIMING)
    if not meta:
        return None, None
    return meta.get("queue_ms"), meta.get("run_ms")


class VirtualClient:
    def __init__(self, index: int, settings: LoadSettings) -> None:
        self.name = f"bench-{index}"
        self.settings = settings
        self.rng = random.Random(settings.seed * 1000 + index)
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None

    def pick_kind(self) -> str:
        kinds = [kind for kind in KINDS if self.settings.mix.get(kind, 0) > 0]
        weights = [self.settings.mix[kind] for kind in kinds]
        return self.rng.choices(kinds, weights)[0]

    async def connect(self) -> None:
        if self.writer is None:
            self.reader, self.writer = await asyncio.open_connection(self.settings.host, self.settings.port)

    async def disconnect(self) -> None:
        if self.writer is not None:
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except OSError:
                pass
        self.reader = self.writer = None

    async def run(self, samples: List[Sample]) -> None:
        try:
            for request_id in range(1, self.settings.requests_per_client + 1):
                samples.append(await self.one_request(request_id))
        finally:
            await self.disconnect()

    async def send_cancel(self, request_id: int) -> None:
        await asyncio.sleep(self.settings.cancel_after_ms / 1000)
        reader, writer = await asyncio.open_connection(self.settings.host, self.settings.port)
        try:
            writer.write(encode_cancel(request_id, self.name, self.settings))
            await writer.drain()
            await read_response(reader, "io", 0)
        finally:
            writer.close()

    async def one_request(self, request_id: int) -> Sample:
        kind = self.pick_kind()
        name, arguments, stream = build_call(kind, self.settings, self.rng)
        started = time.perf_counter()
        queue_ms = run_ms = None
        canceller = None
        try:
            await self.connect()
            self.writer.write(encode_request(request_id, name, arguments, stream, self.name, self.settings))
            await self.writer.drain()
            if kind == "explicit_cancel":
                canceller = asyncio.ensure_future(self.send_cancel(request_id))
            status, payload = await asyncio.wait_for(
                read_response(self.reader, kind, self.settings.slow_read_ms / 1000), self.settings.client_timeout
            )
            outcome = classify(status, payload)
            queue_ms, run_ms = server_timing(payload)
            if status != 200:
                await self.disconnect()
        except Disconnect:
            await self.disconnect()
            outcome = "disconnected"
        except asyncio.TimeoutError:
            await self.disconnect()
            outcome = "client_timeout"
        except (OSError, asyncio.IncompleteReadError, ValueError):
            await self.disconnect()
            outcome = "network_error"
        if canceller is not None:
            try:
                await canceller
            except (OSError, asyncio.IncompleteReadError, ValueError):
                pass
        return Sample(kind, outcome, time.perf_counter() - started, queue_ms, run_ms)

async def run_load(settings: LoadSettings) -> LoadResult:
    result = LoadResult()
    clients = [VirtualClient(index, settings) for index in range(settings.clients)]
    started = time.perf_counter()
    await asyncio.gather(*(client.run(result.samples) for client in clients))
    result.wall_seconds = time.perf_counter() - started
    return result

def in_ms(summary: Dict[str, float], scale: float) -> Dict[str, Any]:
    return {name: value if name == "count" else round(value * scale, 2) for name, value in summary.items()}

def summarise_run(result: LoadResult) -> Dict[str, Any]:
    outcomes: Dict[str, int] = {}
    by_kind: Dict[str, Dict[str, int]] = {}
    for sample in result.samples:
        outcomes[sample.outcome] = outcomes.get(sample.outcome, 0) + 1
        kind = by_kind.setdefault(sample.kind, {})
        kind[sample.outcome] = kind.get(sample.outcome, 0) + 1
    total = len(result.samples)
    wall = max(result.wall_seconds, 1e-9)
    queue_waits = [sample.queue_ms for sample in result.samples if sample.queue_ms is not None]
    run_times = [sample.run_ms for sample in result.samples if sample.run_ms is not None]
    return {
        "total": total,
        "successful": outcomes.get("success", 0),
        "failed": sum(outcomes.get(name, 0) for name in ("tool_error", "protocol_error", "network_error")),
        "cancelled": outcomes.get("cancelled", 0) + outcomes.get("disconnected", 0),
        "timed_out": sum(outcomes.get(name, 0) for name in ("timeout", "queue_timeout", "client_timeout")),
        "rejected": outcomes.get("rejected", 0),
        "outcomes": outcomes,
        "outcomes_by_kind": by_kind,
        "wall_seconds": round(wall, 4),
        "throughput_rps": round(total / wall, 2),
        "success_rps": round(outcomes.get("success", 0) / wall, 2),
        "latency_ms": in_ms(summarise(sample.latency for sample in result.samples), 1000),
        "server_queue_ms": in_ms(summarise(queue_waits), 1),
        "server_run_ms": in_ms(summarise(run_times), 1),
    }
