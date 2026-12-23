"""Build a runtime from configuration, set up logging and handle stop signals."""

import logging
import signal
import sys
from typing import Any

from runtime.config import ServerConfig
from runtime.engine import Runtime
from tools import build_registry

logger = logging.getLogger("runtime.bootstrap")


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), stream=sys.stderr, format="%(message)s")

def interrupt(signal_number, frame) -> None:
    raise KeyboardInterrupt

def install_stop_signals(handler=interrupt, names=("SIGTERM", "SIGBREAK")) -> None:
    for name in names:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), handler)

def build_runtime(config: ServerConfig) -> Runtime:
    registry = build_registry(config.tool_set, config.plugins)
    runtime = Runtime(config, registry)
    if registry.has_category("cpu"):
        runtime.executor.warm_up()
    return runtime

def check_agent_model(config: ServerConfig) -> bool:
    if not config.agent_enabled:
        return True
    from agent.model_adapter import ModelError, build_model_adapter
    from agent.providers.openai_compat import display_url
    model = build_model_adapter(config)
    try:
        model.check_ready()
    except ModelError as problem:
        print(f"error: {problem}", file=sys.stderr)
        return False
    logger.info("agent model: provider=%s model=%s endpoint=%s", config.llm_provider, config.llm_model,
                display_url(getattr(model, "base_url", "")))
    return True

def build_agent(config: ServerConfig, runtime: Runtime) -> Any:
    if not config.agent_enabled:
        return None
    from agent.service import build_agent_service
    return build_agent_service(config, runtime)
