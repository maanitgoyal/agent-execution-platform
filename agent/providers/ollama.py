"""Ollama through its OpenAI-compatible API. Only the defaults, error messages and readiness check differ."""

from typing import List

from agent.model_adapter import ModelError
from agent.providers.openai_compat import OpenAICompatibleAdapter, classify_http_error, display_url

DEFAULT_BASE_URL = "http://localhost:11434/v1"


def has_model(name: str, available: List[str]) -> bool:
    return name in available or (":" not in name and f"{name}:latest" in available)

def missing_model(model: str) -> ModelError:
    return ModelError(f"Ollama does not have the model '{model}'. Download it with 'ollama pull {model}' "
                      "or list the installed models with 'ollama list'", "model_not_found", 404)


class OllamaAdapter(OpenAICompatibleAdapter):
    provider = "ollama"
    request_timeout_is_idle = True

    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 180.0,
                 reasoning_effort: str = "") -> None:
        super().__init__(model, base_url, "", timeout, reasoning_effort)

    async def complete(self, messages, tools, model=None, on_text=None, timeout=None):
        # Stream even when the caller does not want text deltas. Local thinking can run for
        # several minutes while tokens keep arriving, so the timeout has to be an idle limit.
        return await super().complete(messages, tools, model, on_text or (lambda _piece: None), timeout)

    def check_ready(self, timeout: float = 5.0) -> None:
        if not has_model(self.model, self.list_models(timeout)):
            raise missing_model(self.model)

    def http_error(self, status: int, detail: str, model: str) -> ModelError:
        if status == 404 and "model" in detail.lower():
            return missing_model(model)
        if status == 404:
            return ModelError(f"Ollama has no OpenAI-compatible API at {display_url(self.base_url)}. "
                              "The base URL should end in /v1", "bad_request", 404)
        return classify_http_error(status, detail)

    def connection_error(self, problem: Exception) -> ModelError:
        return ModelError(f"could not reach Ollama at {display_url(self.base_url)}. Start it with 'ollama serve' "
                          "or open the Ollama app, and check --llm-base-url", "connection")

    def timeout_error(self, timeout: float) -> ModelError:
        return ModelError(f"Ollama sent no response data for {timeout:g} seconds. The model may still be loading "
                          "or the machine may be slow. Try a larger --llm-timeout", "timeout")
