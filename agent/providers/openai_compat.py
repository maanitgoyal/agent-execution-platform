"""Adapter for OpenAI-compatible Chat Completions APIs, hosted or local, using only the standard library."""

import asyncio
import json
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

from agent.model_adapter import ModelAdapter, ModelError
from agent.models import Message, ModelReply, ToolCallRequest, ToolSpec, Usage

WIRE_NAME = re.compile(r"[^A-Za-z0-9_-]")


def display_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))

def wire_names(tools: Sequence[ToolSpec]) -> Dict[str, str]:
    names: Dict[str, str] = {}
    for tool in tools:
        candidate = WIRE_NAME.sub("_", tool.name)[:64] or "tool"
        base, suffix = candidate, 2
        while candidate in names:
            candidate = f"{base[:60]}_{suffix}"
            suffix += 1
        names[candidate] = tool.name
    return names

def encode_messages(messages: Sequence[Message], to_wire: Dict[str, str]) -> List[Dict[str, Any]]:
    encoded = []
    for message in messages:
        if message.role == "tool":
            encoded.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
        elif message.role == "assistant" and message.tool_calls:
            encoded.append({
                "role": "assistant",
                "content": message.content or None,
                "tool_calls": [
                    {"id": call.call_id, "type": "function",
                     "function": {"name": to_wire.get(call.name, call.name),
                                  "arguments": json.dumps(call.arguments if call.arguments is not None else {})}}
                    for call in message.tool_calls
                ],
            })
        else:
            encoded.append({"role": message.role, "content": message.content})
    return encoded

def encode_tools(tools: Sequence[ToolSpec], to_wire: Dict[str, str]) -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": to_wire[tool.name], "description": tool.description,
                                          "parameters": tool.input_schema}}
        for tool in tools
    ]

def parse_tool_call(call_id: str, wire_name: str, raw_arguments: Any, from_wire: Dict[str, str]) -> ToolCallRequest:
    name = from_wire.get(wire_name, wire_name)
    if isinstance(raw_arguments, dict):
        return ToolCallRequest(call_id, name, raw_arguments)
    if raw_arguments is None:
        raw_arguments = "{}"
    if not isinstance(raw_arguments, str):
        return ToolCallRequest(call_id, name, None, "arguments must be a JSON object")
    try:
        arguments = json.loads(raw_arguments or "{}")
    except ValueError:
        return ToolCallRequest(call_id, name, None, "arguments were not valid JSON")
    if not isinstance(arguments, dict):
        return ToolCallRequest(call_id, name, None, "arguments must be a JSON object")
    return ToolCallRequest(call_id, name, arguments)

def parse_usage(raw: Any) -> Optional[Usage]:
    if not isinstance(raw, dict):
        return None
    return Usage(int(raw.get("prompt_tokens") or 0), int(raw.get("completion_tokens") or 0))

def parse_reply(body: Dict[str, Any], from_wire: Dict[str, str]) -> ModelReply:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0].get("message"), dict):
        raise ModelError("the model response had no message", kind="invalid_response")
    message = choices[0]["message"]
    calls = []
    for index, raw in enumerate(message.get("tool_calls") or []):
        function = raw.get("function") or {}
        calls.append(parse_tool_call(raw.get("id") or f"call_{index}", function.get("name", ""),
                                     function.get("arguments", ""), from_wire))
    return ModelReply(
        text=message.get("content") or "",
        tool_calls=calls,
        usage=parse_usage(body.get("usage")),
        finish_reason=choices[0].get("finish_reason") or "",
        model=body.get("model") or "",
    )

def classify_http_error(status: int, detail: str) -> ModelError:
    if status in (401, 403):
        return ModelError(f"the provider rejected the credentials ({status})", "auth", status)
    if status == 429:
        return ModelError("the provider is rate limiting requests", "rate_limit", status)
    if status in (408, 504):
        return ModelError("the provider timed out", "timeout", status)
    if status >= 500:
        return ModelError(f"the provider failed ({status})", "server", status)
    if "context_length" in detail or "maximum context" in detail:
        return ModelError("the conversation is longer than the model's context window", "context_length", status)
    return ModelError(f"the provider rejected the request ({status}): {detail[:200]}", "bad_request", status)


class StreamAssembler:
    def __init__(self, from_wire: Dict[str, str], on_text: Callable[[str], None]) -> None:
        self.from_wire = from_wire
        self.on_text = on_text
        self.text: List[str] = []
        self.calls: Dict[int, Dict[str, str]] = {}
        self.usage: Optional[Usage] = None
        self.finish_reason = ""
        self.model = ""

    def feed(self, chunk: Dict[str, Any]) -> None:
        self.model = chunk.get("model") or self.model
        self.usage = parse_usage(chunk.get("usage")) or self.usage
        for choice in chunk.get("choices") or []:
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self.text.append(delta["content"])
                self.on_text(delta["content"])
            for part in delta.get("tool_calls") or []:
                slot = self.calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
                function = part.get("function") or {}
                slot["id"] = part.get("id") or slot["id"]
                slot["name"] += function.get("name") or ""
                piece = function.get("arguments")
                if isinstance(piece, dict):
                    slot["arguments"] = piece
                elif isinstance(slot["arguments"], str):
                    slot["arguments"] += piece or ""

    def reply(self) -> ModelReply:
        calls = [
            parse_tool_call(slot["id"] or f"call_{index}", slot["name"], slot["arguments"], self.from_wire)
            for index, slot in sorted(self.calls.items())
        ]
        return ModelReply("".join(self.text), calls, self.usage, self.finish_reason, self.model)


class OpenAICompatibleAdapter(ModelAdapter):
    provider = "openai"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str = "",
                 timeout: float = 60.0, reasoning_effort: str = "") -> None:
        super().__init__(model)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._lock = threading.Lock()
        self._response: Any = None

    def check_ready(self, timeout: float = 5.0) -> None:
        host = urllib.parse.urlsplit(self.base_url).hostname or ""
        if (host == "api.openai.com" or host.endswith(".openai.com")) and not self._api_key:
            raise ModelError(
                "no API key found for the hosted OpenAI endpoint. Set OPENAI_API_KEY "
                "or the environment variable named by --llm-api-key-env",
                "auth",
            )

    def abort(self) -> None:
        with self._lock:
            response = self._response
        if response is not None:
            try:
                response.close()
            except OSError:
                pass

    def _remember(self, response: Any) -> None:
        with self._lock:
            self._response = response

    async def complete(self, messages, tools, model=None, on_text=None, timeout=None) -> ModelReply:
        to_wire = {internal: wire for wire, internal in wire_names(tools).items()}
        from_wire = {wire: internal for internal, wire in to_wire.items()}
        body: Dict[str, Any] = {"model": model or self.model, "messages": encode_messages(messages, to_wire)}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = encode_tools(tools, to_wire)
            body["tool_choice"] = "auto"
        limit = min(timeout, self.timeout) if timeout is not None else self.timeout
        try:
            if on_text is None:
                return await asyncio.to_thread(self._send, body, from_wire, limit)
            loop = asyncio.get_running_loop()
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            assembler = StreamAssembler(from_wire, lambda piece: loop.call_soon_threadsafe(on_text, piece))
            status = await asyncio.to_thread(self._stream, body, assembler, limit)
            reply = assembler.reply()
            reply.http_status = int(status)
            return reply
        except asyncio.CancelledError:
            self.abort()
            raise

    def list_models(self, timeout: float = 5.0) -> List[str]:
        with self._request("GET", "/models", None, timeout, self.model) as response:
            try:
                payload = json.loads(response.read().decode("utf-8"))
            except (ValueError, UnicodeDecodeError, socket.timeout, TimeoutError):
                raise ModelError("the provider sent an unreadable model list", "invalid_response") from None
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            raise ModelError("the provider sent an unexpected model list", "invalid_response")
        return [entry["id"] for entry in entries if isinstance(entry, dict) and isinstance(entry.get("id"), str)]

    def http_error(self, status: int, detail: str, model: str) -> ModelError:
        return classify_http_error(status, detail)

    def connection_error(self, problem: Exception) -> ModelError:
        return ModelError(f"could not reach the provider: {type(problem).__name__}", "connection")

    def timeout_error(self, timeout: float) -> ModelError:
        return ModelError("the provider did not answer in time", "timeout")

    def _open(self, body: Dict[str, Any], timeout: float) -> Any:
        return self._request("POST", "/chat/completions", body, timeout, body["model"])

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]], timeout: float, model: str) -> Any:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base_url + path, data, headers, method=method)
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as problem:
            detail = problem.read(2000).decode("utf-8", "replace")
            problem.close()
            raise self.http_error(problem.code, detail, model) from None
        except (socket.timeout, TimeoutError):
            raise self.timeout_error(timeout) from None
        except (urllib.error.URLError, OSError) as problem:
            raise self.connection_error(problem) from None

    def _send(self, body: Dict[str, Any], from_wire: Dict[str, str], timeout: float) -> ModelReply:
        response = self._open(body, timeout)
        self._remember(response)
        try:
            try:
                payload = json.loads(response.read().decode("utf-8"))
            except (socket.timeout, TimeoutError):
                raise self.timeout_error(timeout) from None
            except (ValueError, UnicodeDecodeError, OSError):
                raise ModelError("the provider sent an unreadable response", "invalid_response") from None
            status = getattr(response, "status", 200) or 200
        finally:
            response.close()
            self._remember(None)
        if not isinstance(payload, dict):
            raise ModelError("the provider sent an unexpected response", "invalid_response")
        reply = parse_reply(payload, from_wire)
        reply.http_status = int(status)
        return reply

    def _stream(self, body: Dict[str, Any], assembler: StreamAssembler, timeout: float) -> int:
        response = self._open(body, timeout)
        self._remember(response)
        try:
            try:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return int(getattr(response, "status", 200) or 200)
                    assembler.feed(json.loads(data))
            except (ValueError, UnicodeDecodeError):
                raise ModelError("the provider sent an unreadable stream", "invalid_response") from None
            except (socket.timeout, TimeoutError):
                raise self.timeout_error(timeout) from None
            except OSError:
                raise ModelError("the provider connection closed before the reply finished", "connection") from None
            return int(getattr(response, "status", 200) or 200)
        finally:
            response.close()
            self._remember(None)
