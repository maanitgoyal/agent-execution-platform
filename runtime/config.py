"""Command-line configuration shared by the threaded and asyncio servers."""

import argparse
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

from runtime.scheduler import POLICIES

DEFAULT_PORTS = {"threaded": 51000, "async": 51001, "mcp": 51002}
LLM_PROVIDERS = ("none", "openai", "ollama")
PROVIDER_BASE_URLS = {"openai": "https://api.openai.com/v1", "ollama": "http://localhost:11434/v1"}
PROVIDER_TIMEOUTS = {"openai": 60.0, "ollama": 180.0}
REASONING_EFFORTS = ("none", "low", "medium", "high")


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 51000
    analysis_delay: float = 0.5
    tool_set: str = "assignment"
    api_key: str = field(default="", repr=False)
    max_connections: int = 64
    max_queue: int = 256
    max_concurrent: int = 32
    max_per_client: int = 8
    schedule_policy: str = "fifo"
    queue_timeout: float = 30.0
    execution_timeout: float = 3600.0
    request_timeout: float = 3600.0
    idle_timeout: float = 120.0
    write_timeout: float = 30.0
    cancel_grace: float = 2.0
    shutdown_grace: float = 5.0
    thread_workers: int = 32
    process_workers: int = 2
    stream_buffer: int = 64
    plugins: List[str] = field(default_factory=list)
    log_level: str = "WARNING"
    llm_provider: str = "none"
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout: float = 60.0
    llm_reasoning_effort: str = ""
    agent_max_iterations: int = 8
    agent_max_tool_calls: int = 20
    agent_concurrency: int = 4
    agent_max_tasks: int = 8
    agent_token_budget: int = 0
    agent_timeout: float = 300.0
    agent_max_retries: int = 2
    agent_allow_tools: List[str] = field(default_factory=list)
    agent_deny_tools: List[str] = field(default_factory=list)
    agent_context_tokens: int = 6000
    agent_reserve_output_tokens: int = 512
    agent_approval: str = "writes"
    agent_approval_mode: str = "required"
    agent_approval_ttl: float = 120.0
    agent_approver_key_env: str = "AGENT_APPROVER_KEY"
    mcp_servers: List[str] = field(default_factory=list)
    mcp_connect_timeout: float = 30.0
    mcp_call_timeout: float = 300.0

    @property
    def agent_enabled(self) -> bool:
        return self.llm_provider != "none"


def port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as problem:
        raise argparse.ArgumentTypeError("port must be an integer from 0 to 65535") from problem
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be an integer from 0 to 65535")
    return port

def seconds(value: str) -> float:
    try:
        amount = float(value)
    except ValueError as problem:
        raise argparse.ArgumentTypeError("time must be a finite nonnegative number") from problem
    if not math.isfinite(amount) or amount < 0:
        raise argparse.ArgumentTypeError("time must be a finite nonnegative number")
    return amount

def positive_seconds(value: str) -> float:
    amount = seconds(value)
    if amount == 0:
        raise argparse.ArgumentTypeError("timeout must be positive")
    return amount

def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as problem:
        raise argparse.ArgumentTypeError("value must be a positive integer") from problem
    if number < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number

def nonnegative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as problem:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer") from problem
    if number < 0:
        raise argparse.ArgumentTypeError("value must be a nonnegative integer")
    return number

def build_parser(kind: str) -> argparse.ArgumentParser:
    label = {"threaded": "Threaded", "async": "Asyncio", "mcp": "Official MCP SDK"}[kind]
    parser = argparse.ArgumentParser(description=f"{label} concurrent tool execution server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=port_number, default=DEFAULT_PORTS[kind])
    parser.add_argument("--analysis-delay", type=seconds, default=0.5)
    parser.add_argument("--tool-set", choices=("assignment", "full", "agent"), default="assignment")
    parser.add_argument("--api-key", default=None, help="prefer the RUNTIME_API_KEY environment variable")
    parser.add_argument("--max-connections", type=positive_int, default=64)
    parser.add_argument("--max-queue", type=nonnegative_int, default=256)
    parser.add_argument("--max-concurrent", type=positive_int, default=32)
    parser.add_argument("--max-per-client", type=positive_int, default=8)
    parser.add_argument("--schedule-policy", choices=POLICIES, default="fifo")
    parser.add_argument("--queue-timeout", type=seconds, default=30.0)
    parser.add_argument("--execution-timeout", type=positive_seconds, default=3600.0)
    parser.add_argument("--request-timeout", type=positive_seconds, default=3600.0)
    parser.add_argument("--idle-timeout", type=positive_seconds, default=120.0)
    parser.add_argument("--write-timeout", type=positive_seconds, default=30.0)
    parser.add_argument("--cancel-grace", type=seconds, default=2.0,
                        help="seconds a stopped CPU task gets before its worker process is terminated")
    parser.add_argument("--shutdown-grace", type=seconds, default=5.0,
                        help="seconds running calls get to finish when the server stops")
    parser.add_argument("--thread-workers", type=positive_int, default=None)
    parser.add_argument("--process-workers", type=positive_int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--stream-buffer", type=positive_int, default=64)
    parser.add_argument("--plugin", action="append", default=[], help="module with a register(registry) function")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="WARNING")
    agent = parser.add_argument_group("agent", "the LLM agent API, off unless --llm-provider is set")
    agent.add_argument("--llm-provider", choices=LLM_PROVIDERS, default="none",
                       help="openai means any OpenAI-compatible Chat Completions endpoint. ollama means a local "
                            "Ollama server, which never receives an API key")
    agent.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", ""))
    agent.add_argument("--llm-base-url", default=None,
                       help="defaults to LLM_BASE_URL or https://api.openai.com/v1 for openai, "
                            "and to http://localhost:11434/v1 for ollama")
    agent.add_argument("--llm-api-key-env", default="OPENAI_API_KEY",
                       help="name of the environment variable that holds the provider API key (openai only)")
    agent.add_argument("--llm-api-key", dest="llm_api_key_flag", default=None, help=argparse.SUPPRESS)
    agent.add_argument("--llm-timeout", type=positive_seconds, default=None,
                       help="seconds per model request, 60 for openai and 180 for ollama by default")
    agent.add_argument("--llm-reasoning-effort", choices=REASONING_EFFORTS, default=None,
                       help="sent as reasoning_effort when set. none turns off qwen3 thinking on Ollama")
    agent.add_argument("--agent-max-iterations", type=positive_int, default=8)
    agent.add_argument("--agent-max-tool-calls", type=positive_int, default=20)
    agent.add_argument("--agent-concurrency", type=positive_int, default=4,
                       help="tool calls one agent task may run at the same time")
    agent.add_argument("--agent-max-tasks", type=positive_int, default=8)
    agent.add_argument("--agent-token-budget", type=nonnegative_int, default=0, help="0 means no limit")
    agent.add_argument("--agent-timeout", type=positive_seconds, default=300.0)
    agent.add_argument("--agent-max-retries", type=nonnegative_int, default=2)
    agent.add_argument("--agent-allow-tool", action="append", default=[], help="repeat to build an allowlist")
    agent.add_argument("--agent-deny-tool", action="append", default=[], help="repeat to deny a tool")
    agent.add_argument("--agent-context-tokens", type=positive_int, default=6000,
                       help="estimated tokens kept for one model request, not an exact count")
    agent.add_argument("--agent-reserve-output-tokens", type=nonnegative_int, default=512,
                       help="estimated tokens reserved for the model reply")
    agent.add_argument("--agent-approval", choices=("writes", "all", "none"), default="writes",
                       help="which tool calls need approval")
    agent.add_argument("--agent-approval-mode", choices=("required", "interactive", "development"), default="required",
                       help="required denies writes, interactive waits for an approver, development auto-approves")
    agent.add_argument("--agent-approval-ttl", type=positive_seconds, default=120.0,
                       help="seconds a pending approval stays open")
    agent.add_argument("--agent-approver-key-env", default="AGENT_APPROVER_KEY",
                       help="environment variable holding the approver key. Not the requester API key")
    agent.add_argument("--mcp-server", action="append", default=[],
                       help="external MCP server for the agent, as name=URL or name=stdio:command args")
    agent.add_argument("--mcp-connect-timeout", type=positive_seconds, default=30.0)
    agent.add_argument("--mcp-call-timeout", type=positive_seconds, default=300.0)
    return parser

def llm_base_url(provider: str, given: Optional[str]) -> str:
    if given:
        return given
    if provider == "openai" and os.environ.get("LLM_BASE_URL"):
        return os.environ["LLM_BASE_URL"]
    return PROVIDER_BASE_URLS.get(provider, "")

def parse_server_args(argv: Optional[List[str]] = None, kind: str = "threaded") -> ServerConfig:
    parser = build_parser(kind)
    return config_from_args(parser, parser.parse_args(argv))

def config_from_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ServerConfig:
    thread_workers = args.thread_workers or args.max_concurrent
    if thread_workers < args.max_concurrent:
        parser.error("--thread-workers must be at least --max-concurrent")
    api_key = args.api_key if args.api_key is not None else os.environ.get("RUNTIME_API_KEY", "")
    if args.llm_api_key_flag is not None:
        parser.error("provider keys are only read from the environment. Use --llm-api-key-env NAME")
    if args.llm_provider != "none" and not args.llm_model:
        parser.error("--llm-model (or LLM_MODEL) is required when an LLM provider is set")
    return ServerConfig(
        host=args.host,
        port=args.port,
        analysis_delay=args.analysis_delay,
        tool_set=args.tool_set,
        api_key=api_key,
        max_connections=args.max_connections,
        max_queue=args.max_queue,
        max_concurrent=args.max_concurrent,
        max_per_client=args.max_per_client,
        schedule_policy=args.schedule_policy,
        queue_timeout=args.queue_timeout,
        execution_timeout=args.execution_timeout,
        request_timeout=args.request_timeout,
        idle_timeout=args.idle_timeout,
        write_timeout=args.write_timeout,
        cancel_grace=args.cancel_grace,
        shutdown_grace=args.shutdown_grace,
        thread_workers=thread_workers,
        process_workers=args.process_workers,
        stream_buffer=args.stream_buffer,
        plugins=list(args.plugin),
        log_level=args.log_level,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_base_url=llm_base_url(args.llm_provider, args.llm_base_url),
        llm_api_key_env=args.llm_api_key_env,
        llm_timeout=args.llm_timeout or PROVIDER_TIMEOUTS.get(args.llm_provider, 60.0),
        llm_reasoning_effort=args.llm_reasoning_effort or "",
        agent_max_iterations=args.agent_max_iterations,
        agent_max_tool_calls=args.agent_max_tool_calls,
        agent_concurrency=args.agent_concurrency,
        agent_max_tasks=args.agent_max_tasks,
        agent_token_budget=args.agent_token_budget,
        agent_timeout=args.agent_timeout,
        agent_max_retries=args.agent_max_retries,
        agent_allow_tools=list(args.agent_allow_tool),
        agent_deny_tools=list(args.agent_deny_tool),
        agent_context_tokens=args.agent_context_tokens,
        agent_reserve_output_tokens=args.agent_reserve_output_tokens,
        agent_approval=args.agent_approval,
        agent_approval_mode=args.agent_approval_mode,
        agent_approval_ttl=args.agent_approval_ttl,
        agent_approver_key_env=args.agent_approver_key_env,
        mcp_servers=list(args.mcp_server),
        mcp_connect_timeout=args.mcp_connect_timeout,
        mcp_call_timeout=args.mcp_call_timeout,
    )
