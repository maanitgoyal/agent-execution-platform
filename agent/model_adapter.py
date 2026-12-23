"""The provider-independent model interface, a scripted model for tests and the adapter factory."""

import asyncio
import copy
import os
from typing import Any, Callable, List, Optional, Sequence, Union

from agent.models import Message, ModelReply, ToolCallRequest, ToolSpec, Usage

RETRYABLE_KINDS = ("rate_limit", "timeout", "connection", "server")


class ModelError(Exception):
    def __init__(self, message: str, kind: str = "error", status: Optional[int] = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


class ModelAdapter:
    provider = "base"
    request_timeout_is_idle = False

    def __init__(self, model: str) -> None:
        self.model = model

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        model: Optional[str] = None,
        on_text: Optional[Callable[[str], None]] = None,
        timeout: Optional[float] = None,
    ) -> ModelReply:
        raise NotImplementedError

    def check_ready(self, timeout: float = 5.0) -> None:
        pass

    def abort(self) -> None:
        return None


ScriptStep = Union[ModelReply, Exception, Callable[[List[Message], List[ToolSpec]], ModelReply]]


class ScriptedModel(ModelAdapter):
    provider = "scripted"

    def __init__(self, steps: Sequence[ScriptStep], delay: float = 0.0, model: str = "scripted") -> None:
        super().__init__(model)
        self.steps = list(steps)
        self.delay = delay
        self.requests: List[List[Message]] = []
        self.offered_tools: List[List[str]] = []

    async def complete(self, messages, tools, model=None, on_text=None, timeout=None) -> ModelReply:
        self.requests.append(copy.deepcopy(list(messages)))
        self.offered_tools.append([tool.name for tool in tools])
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self.steps:
            raise ModelError("the scripted model has no more replies", kind="invalid_response")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        reply = step(list(messages), list(tools)) if callable(step) else step
        if on_text is not None and reply.text:
            on_text(reply.text)
        return copy.deepcopy(reply)


def text_reply(text: str, input_tokens: int = 10, output_tokens: int = 5) -> ModelReply:
    return ModelReply(text=text, usage=Usage(input_tokens, output_tokens), finish_reason="stop")

def tool_reply(*calls: Any, text: str = "", input_tokens: int = 10, output_tokens: int = 5) -> ModelReply:
    requests = [ToolCallRequest(call_id, name, arguments) for call_id, name, arguments in calls]
    return ModelReply(text=text, tool_calls=requests, usage=Usage(input_tokens, output_tokens), finish_reason="tool_calls")

def build_model_adapter(config: Any) -> Optional[ModelAdapter]:
    from runtime.config import PROVIDER_BASE_URLS
    if config.llm_provider == "none":
        return None
    base_url = config.llm_base_url or PROVIDER_BASE_URLS.get(config.llm_provider, "")
    if config.llm_provider == "openai":
        from agent.providers.openai_compat import OpenAICompatibleAdapter
        return OpenAICompatibleAdapter(
            model=config.llm_model,
            base_url=base_url,
            api_key=os.environ.get(config.llm_api_key_env, ""),
            timeout=config.llm_timeout,
            reasoning_effort=config.llm_reasoning_effort,
        )
    if config.llm_provider == "ollama":
        from agent.providers.ollama import OllamaAdapter
        return OllamaAdapter(config.llm_model, base_url, config.llm_timeout, config.llm_reasoning_effort)
    raise ValueError(f"unknown model provider: {config.llm_provider}")
