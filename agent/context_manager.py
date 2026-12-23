"""Per-task conversation state, context-window trimming and a redacted execution trace."""

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.models import Message, ModelReply, ToolCallRequest, ToolOutcome

SENSITIVE_KEY = re.compile(r"pass(word)?|secret|token|api[_-]?key|authori[sz]ation|credential|cookie", re.I)
SYSTEM_PROMPT = (
    "You are an agent that completes tasks by calling the tools provided. "
    "Call a tool only when it helps. Calls in the same reply run at the same time. "
    'If one call needs another call\'s result in the same reply, pass {"$ref": "<call id>", "path": "<field>"} '
    "as that argument value. Never invent tool results. When you have enough information, "
    "reply with the final answer and no tool calls."
)


class ContextLimitError(Exception):
    pass


@dataclass
class ContextLimits:
    max_messages: int = 60
    max_chars: int = 60000
    max_result_chars: int = 4000
    max_tokens: int = 6000
    reserve_output_tokens: int = 512


def redact(value: Any, depth: int = 0) -> Any:
    if depth > 6:
        return "[nested]"
    if isinstance(value, dict):
        return {key: "[redacted]" if SENSITIVE_KEY.search(str(key)) else redact(item, depth + 1)
                for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, depth + 1) for item in value[:20]]
    if isinstance(value, str) and len(value) > 200:
        return value[:200] + "..."
    return value

def tool_result_content(outcome: ToolOutcome, limit: int) -> str:
    if outcome.ok:
        text = outcome.value if isinstance(outcome.value, str) else json.dumps(outcome.value, ensure_ascii=False)
    else:
        text = json.dumps({"error": outcome.error or outcome.status, "status": outcome.status})
    if len(text) > limit:
        return text[:limit] + f"... [truncated {len(text) - limit} characters]"
    return text

def message_size(message: Message) -> int:
    size = len(message.content)
    for call in message.tool_calls:
        size += len(call.name) + len(json.dumps(call.arguments or {}))
    return size

KEEP = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{2,}|\d+(?:\.\d+)?")

def estimate_tokens(text: str) -> int:
    """Conservative token estimate. Three characters count as one token. This is not an exact count."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)

def message_tokens(message: Message) -> int:
    tokens = 4 + estimate_tokens(message.role) + estimate_tokens(message.content)
    if message.tool_call_id:
        tokens += estimate_tokens(message.tool_call_id)
    if message.tool_name:
        tokens += estimate_tokens(message.tool_name)
    for call in message.tool_calls:
        tokens += estimate_tokens(call.call_id) + estimate_tokens(call.name)
        tokens += estimate_tokens(json.dumps(call.arguments or {}, ensure_ascii=False))
    return tokens

def tool_tokens(tools: Any) -> int:
    total = 0
    for tool in tools or []:
        total += estimate_tokens(tool.name) + estimate_tokens(tool.description)
        total += estimate_tokens(json.dumps(tool.input_schema, ensure_ascii=False))
    return total


class AgentContext:
    def __init__(self, task_id: str, task: str, limits: Optional[ContextLimits] = None,
                 system_prompt: str = SYSTEM_PROMPT) -> None:
        self.task_id = task_id
        self.limits = limits or ContextLimits()
        self.messages: List[Message] = [Message("system", system_prompt), Message("user", task)]
        self.trace: List[Dict[str, Any]] = []
        self.status = "running"
        self.trimmed_groups = 0
        self._started = time.perf_counter()

    def add_assistant(self, reply: ModelReply) -> None:
        self.messages.append(Message("assistant", reply.text, list(reply.tool_calls)))

    def add_tool_result(self, call: ToolCallRequest, outcome: ToolOutcome) -> None:
        content = tool_result_content(outcome, self.limits.max_result_chars)
        self.messages.append(Message("tool", content, tool_call_id=call.call_id, tool_name=call.name))

    def add_user(self, text: str) -> None:
        self.messages.append(Message("user", text))

    def window(self, tools: Any = None) -> List[Message]:
        head, groups = self.messages[:2], self._groups()
        dropped = 0
        notes: List[str] = []
        while self._can_drop(groups) and self._too_big(head, groups, dropped, tools, notes):
            index = self._drop_index(groups)
            notes.append(self._note(groups.pop(index)))
            dropped += 1
        self.trimmed_groups = max(self.trimmed_groups, dropped)
        if self._too_big(head, groups, dropped, tools, notes):
            raise ContextLimitError("the remaining conversation does not fit in the context window")
        window = list(head)
        if dropped:
            window.append(Message("system", f"{dropped} earlier steps were removed to fit the context window. "
                                  + " ".join(notes)))
        for group in groups:
            window.extend(group)
        return window

    def record(self, event: str, fields: Dict[str, Any]) -> None:
        entry = dict(fields)
        entry["at"] = round(time.perf_counter() - self._started, 4)
        entry["event"] = event
        self.trace.append(entry)

    def _groups(self) -> List[List[Message]]:
        groups: List[List[Message]] = []
        for message in self.messages[2:]:
            if message.role == "tool" and groups:
                groups[-1].append(message)
            else:
                groups.append([message])
        return groups

    def _can_drop(self, groups: List[List[Message]]) -> bool:
        protected = self._protected(groups)
        return sum(1 for index in range(len(groups)) if index not in protected) > 0 and len(groups) > 1

    def _protected(self, groups: List[List[Message]]) -> set:
        keep = {len(groups) - 1} if groups else set()
        for index in range(len(groups) - 1, -1, -1):
            if any(message.role == "user" for message in groups[index]):
                keep.add(index)
                break
        return keep

    def _drop_index(self, groups: List[List[Message]]) -> int:
        protected = self._protected(groups)
        for index in range(len(groups)):
            if index not in protected:
                return index
        return 0

    def _note(self, group: List[Message]) -> str:
        bits = []
        for message in group:
            if message.tool_calls:
                bits.append("calls " + ", ".join(call.call_id + ":" + call.name for call in message.tool_calls))
            elif message.role == "tool":
                kept = " ".join(KEEP.findall(message.content)[:12])
                bits.append(f"{message.tool_call_id}={kept or message.content[:80]}")
            elif message.role == "user":
                bits.append("user " + " ".join(KEEP.findall(message.content)[:12]))
        return ". ".join(bits)

    def _too_big(self, head: List[Message], groups: List[List[Message]], dropped: int, tools: Any = None,
                 notes: Optional[List[str]] = None) -> bool:
        note = Message("system", " ".join(notes or []))
        kept = list(head) + ([note] if dropped else []) + [message for group in groups for message in group]
        messages = len(kept)
        chars = sum(message_size(message) for message in kept)
        tokens = sum(message_tokens(message) for message in kept) + tool_tokens(tools)
        room = self.limits.max_tokens - self.limits.reserve_output_tokens if self.limits.max_tokens else 0
        over_tokens = bool(self.limits.max_tokens) and tokens > room
        return messages > self.limits.max_messages or chars > self.limits.max_chars or over_tokens
