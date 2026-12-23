# Concurrent tool execution runtime

A Python server and client that run "tools" for many clients at the same time over HTTP/1.1. It started as my COMP3331 networking assignment (a small MCP-style client and server) and grew into a general runtime with a scheduler, thread and process pools, request lifecycle tracking, deadlines, cancellation, bounded progress streaming, metrics, tests and a load-testing benchmark.

There are two servers, one thread-per-connection and one asyncio. Both run every tool call through the same runtime, so they share the same scheduling rules, limits, deadlines and cancellation behaviour.

This is an MCP-inspired project. It is **not** a full implementation of the official MCP specification or of Streamable HTTP. It speaks the small teaching profile from the course: `server/discover`, `tools/list` and `tools/call` as JSON-RPC 2.0 over `POST /mcp`, with optional progress sent as Server-Sent Events over a chunked response. It also accepts a `notifications/cancelled` message for explicit cancels.

On top of the runtime there is now an optional **agent layer**. Give it a task in plain English and an LLM decides which tools to call, the runtime runs those calls (in parallel when they do not depend on each other), and the model writes the final answer from the real results. The agent only decides what to run. Scheduling, limits, deadlines, cancellation and metrics are still the runtime's job. There is also an optional bridge to the **official MCP Python SDK**, so the runtime's tools can be served to real MCP clients and the agent can use tools from real MCP servers. The design, API, policies and exact MCP coverage are in [`docs/AGENT_PLATFORM.md`](docs/AGENT_PLATFORM.md).

## Architecture

A client sends `POST /agent/tasks` to either HTTP server. The API checks the requester key, then the agent loop builds context, asks a local Ollama model or a hosted OpenAI-compatible model, and plans any tool calls. Independent calls start together. A dependent call waits for its earlier result. Before a tool runs, the execution manager checks the allowlist, denylist, arguments, approval, budgets and timeouts. Write tools need approval. In interactive mode that decision needs a separate approver key. Local tools go through the shared runtime. Remote tools go through the MCP bridge over stdio. Results return to the agent loop as tool messages. Traces record the same path. Deterministic evaluation drives this loop with a scripted model. Live evaluation uses a real model.

Solid arrows are control flow. Dashed arrows are data returning to the caller. The diagram and a longer walkthrough are in [`docs/architecture/system.md`](docs/architecture/system.md).

```mermaid
flowchart TB
    Client["HTTP client"]
    Servers["Threaded or asyncio server"]
    Api["Agent HTTP API<br/>requester API key"]
    Loop["Agent loop"]
    Ctx["Context construction"]
    Sel["Tool selection"]
    Plan["Dependency planner"]
    Exec["Execution coordinator"]
    Policy["Allowlist, denylist, arguments"]
    Approve{"Approval required?"}
    Approver["Approver identity<br/>separate approver key"]
    Budgets["Call and token budgets<br/>timeouts"]
    LocalLLM["Local Ollama"]
    HostedLLM["Hosted OpenAI-compatible API"]
    Runtime["Shared runtime<br/>scheduler, thread pool, process pool, event loop"]
    Bridge["MCP client bridge<br/>tool discovery"]
    Fs["Filesystem MCP server"]
    Fetch["Fetch MCP server"]
    Trace["Execution traces and metrics"]
    Det["Deterministic evaluation"]
    Live["Live LLM evaluation"]

    Client -->|"control: POST /agent/tasks"| Servers
    Servers -->|"control"| Api
    Api -->|"control: start task"| Loop
    Loop -->|"control"| Ctx
    Loop -->|"control: messages and tools"| LocalLLM
    Loop -->|"control: messages and tools"| HostedLLM
    LocalLLM -.->|"data: model reply"| Loop
    HostedLLM -.->|"data: model reply"| Loop
    Loop -->|"control"| Sel
    Loop -->|"control"| Plan
    Plan -->|"control: planned calls"| Exec
    Exec -->|"control"| Policy
    Policy -->|"control"| Approve
    Approve -->|"yes"| Approver
    Approver -->|"approved"| Budgets
    Approve -->|"no"| Budgets
    Approver -.->|"denied"| Loop
    Budgets -->|"control: local tool"| Runtime
    Budgets -->|"control: remote tool"| Bridge
    Bridge -->|"control: stdio"| Fs
    Bridge -->|"control: stdio"| Fetch
    Runtime -.->|"data: tool result"| Loop
    Bridge -.->|"data: tool result"| Loop
    Fs -.->|"data: tool result"| Bridge
    Fetch -.->|"data: tool result"| Bridge
    Loop -.->|"data: final answer"| Client
    Loop -.->|"data"| Trace
    Det -->|"control: scripted model"| Loop
    Live -->|"control: real model"| Loop
```

## What works today

**Implemented and covered by automated tests**

- Every tool call goes through one pipeline: request received, validation, scheduler, executor, result. Both servers use it.
- Scheduler with a global limit, a per-client limit, a per-tool limit, a limit on CPU work equal to the number of worker processes, and a bounded queue. You can pick FIFO or round-robin from the command line.
- Executor with a bounded thread pool for blocking work, a process pool for CPU work and the event loop for async handlers. The asyncio server hands CPU calls straight to the process pool without going through a thread.
- Three time limits: queue wait, execution and an overall deadline. They are enforced on the server and the remaining time is passed to the tool.
- Cancelling queued, starting and running calls, either explicitly or because the client disconnected. Stuck CPU workers are terminated after a grace period and replaced.
- Lifecycle states RECEIVED, QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED and TIMED_OUT, with only legal transitions allowed. Every call ends in exactly one final state.
- Progress streaming that never blocks the tool. Memory per stream is bounded and the final result is always sent last.
- Graceful shutdown with a documented policy for queued and running calls.
- Worker processes never outlive the server, even when the server is killed.
- HTTP limits: headers up to 16 KiB and bodies up to 1 MiB. Bad request lines, missing or conflicting `Content-Length` headers, chunked request bodies, the wrong method and the wrong path all get a proper error. There is also an idle timeout, a connection limit and a write timeout.
- Invalid JSON and invalid JSON-RPC get errors -32700 and -32600, and the connection stays usable afterwards.
- Optional API key. It is checked before any tool runs, the comparison is constant-time, and the key is never logged or shown in metrics.
- Thread-safe metrics per tool, for the scheduler and for the executors. Client ids are hashed and arguments are never recorded.
- Plugin tools loaded with `--plugin module.name`.
- Assignment mode still works. `server.py` with no options behaves like the original assignment server, and the original `client.py` passes against both servers.

**Agent platform (optional, off unless `--llm-provider` is set)**

- An agent loop that sends the task and the tool list to a model, runs the tool calls it asks for, feeds the results back and repeats until the model answers. It stops at an iteration limit, a tool call budget, a token budget, an overall deadline or a cancel.
- A provider-independent model interface. `--llm-provider openai` talks to any OpenAI-compatible Chat Completions endpoint. `--llm-provider ollama` talks to a local Ollama server and never sends an API key. Errors are classified and only temporary ones are retried. Streaming text is supported. Local setup is in [`docs/OLLAMA.md`](docs/OLLAMA.md).
- Tool calls in one model reply run at the same time. A call can depend on another call's result through an explicit `{"$ref": "<call id>", "path": "..."}` argument. Dependencies are checked for unknown ids and cycles before anything runs.
- Every agent tool call goes through the same runtime pipeline as an `/mcp` call, so the global, per-client and per-tool limits still apply. Cancelling a task cancels its running tool calls in the runtime.
- Policies the model cannot change: unknown tools and invalid arguments are rejected before they run, an allowlist, a denylist, approval for write tools, budgets, and retries only for temporary failures of read-only or idempotent tools. A requester cannot approve their own write by sending `approved_tools`.
- `POST /agent/tasks` on both servers, with a JSON summary or a stream of progress events, plus lookup and cancel by task id. Interactive approval uses a separate approver key.
- Agent metrics in the same metrics snapshot and a redacted trace per task that links the task, its model requests, its tool calls and their runtime jobs.
- An MCP server and an MCP tool client built on the official SDK (stdio and Streamable HTTP), tested with the SDK's own client against the 2026-07-28 protocol and the older handshake.
- An evaluation runner with 38 deterministic scenarios, plus JSON and Markdown reports for live runs.

**Implementation limits**

- Blocking and async tools can only be stopped cooperatively. Python cannot safely kill a thread. A thread tool that never checks its stop signal keeps its slot until it returns, even after the client got its timeout or cancel reply.
- Hard termination only exists for CPU tools, and it kills the whole worker process. Anything the tool was doing in that process is lost, which is fine for pure computations but not for tools with side effects.
- On Windows the threaded server can watch at most 500 in-flight calls for disconnects at once, because `select()` there is limited to 512 sockets. Extra calls still run and finish normally. If their client disconnects, the server only notices when it tries to write the reply.
- `X-Client-Id` is trusted as given. It is used for fairness and for matching explicit cancels, not for security. Without it, each connection counts as its own client and explicit cancels cannot find the call.
- Logs are JSON lines on stderr. They include request ids, tool names, states and timings, but never arguments or keys. There is no log shipping or rotation.
- The agent's quality depends on the model. The deterministic tests and evaluation use a scripted model, so they show that the platform behaves correctly, not that any model always picks the right tools. Live results, when a model was actually used, are reported separately from those scripted runs.
- The official MCP bridge covers tools only. It needs the `mcp` package and Python 3.11 or newer. The rest of the project does not.

## Known Limitations

Live Ollama evaluation is not yet consistently passing every scenario. Deterministic evaluation uses a scripted model and last passed all 38 scenarios. That result measures the orchestrator, runtime, policies and evaluation harness. It does not measure a real model.

The remaining live reliability issue is `mixed_parallel_and_dependent`. In the recorded local runs with `qwen3:8b`, that scenario failed tool selection and dependency order. Two thinking-on evaluations passed 11 of 12 and 9 of 12 scenarios. One thinking-off evaluation passed 11 of 12. Other observed live failures included `tool_selection`, `dependency_order`, an occasional `tool_timeout` check, and one `two_independent_reads` timeout after 900 seconds.

Those live failures are associated with live model inference and with the model's tool-selection and dependency behaviour. They are not evidence that the deterministic orchestrator is broken. This project is not production-ready, and these numbers are not a claim of 100 percent live evaluation success. Detailed evaluation results are in [`docs/VALIDATION_REPORT.md`](docs/VALIDATION_REPORT.md).

**Not implemented (future work)**

- HTTPS, sessions and resumable streams on the original servers. The `/mcp` endpoint stays a teaching profile. Full MCP features such as resources, prompts, sampling and OAuth are not implemented anywhere.
- More model providers beyond the OpenAI-compatible adapter and the local Ollama subclass, persistent agent history, and a production identity system beyond the shared approver key.
- HTTP pipelining. The server reads the next request only after the current response is finished.
- Persistent job storage. Job status lives in memory and only the last 1000 finished requests are kept.
- Running across several machines.

## Setup

Run every command from this repository root. The servers, the runtime and the agent use only the Python standard library. There is no core `requirements.txt`.

### 1. Prerequisites

- Python 3.10 or newer for the servers, runtime, agent and deterministic tests
- Python 3.11 or newer if you install the optional MCP SDK
- Git
- `curl` or another HTTP client if you want to send an agent task by hand

Optional:

- [Ollama](https://ollama.com/download) and a tool-calling model such as `qwen3:8b` for local live runs
- A hosted OpenAI-compatible API key for the `openai` provider
- Node.js and `npx` for the official Filesystem MCP server
- `mcp-server-fetch` for the official Fetch MCP server

### 2. Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

The core project needs no `pip install`. Install the optional MCP packages only if you want the official MCP bridge or the MCP tests:

```bash
python -m pip install -r requirements-mcp.txt
```

The official Fetch interoperability tests also need:

```bash
python -m pip install mcp-server-fetch
```

### 5. Configure environment variables

The process reads environment variables. It does not load `.env` automatically. Copy [`.env.example`](.env.example) if you want the local Ollama settings. That file does not include API keys. The local Ollama path does not need any.

| Variable | Required when | Purpose |
|---|---|---|
| `LLM_MODEL` | an LLM provider is set and `--llm-model` is omitted | Model name |
| `OPENAI_API_KEY` | `--llm-provider openai` talks to the hosted OpenAI API | Hosted provider key. The default name can be changed with `--llm-api-key-env` |
| `LLM_BASE_URL` | optional hosted override | Used only by `--llm-provider openai`. Ollama ignores it |
| `RUNTIME_API_KEY` | optional | Requester API key for `/mcp` and `/agent/tasks` |
| `AGENT_APPROVER_KEY` | interactive approval | Separate approver key. Must differ from the requester key |
| `LLM_PROVIDER` | optional live tests | `openai` or `ollama` for `tests.test_live_provider` |
| `LLM_API_KEY_ENV` | optional live tests | Name of the hosted key variable |
| `LLM_REASONING_EFFORT` | optional live tests | Sent as `reasoning_effort` during live provider tests |

On Windows PowerShell:

```powershell
$env:LLM_MODEL = "qwen3:8b"
$env:OPENAI_API_KEY = "your-hosted-key"
```

On macOS or Linux:

```bash
export LLM_MODEL=qwen3:8b
export OPENAI_API_KEY=your-hosted-key
```

If a provider is set without a model, startup fails with `--llm-model (or LLM_MODEL) is required when an LLM provider is set`. Hosted OpenAI with no key fails the startup check with a message that names the missing variable. Ollama never reads `OPENAI_API_KEY`.

### 6. Install Ollama and pull a model

This step is optional. Skip it if you only run deterministic tests.

1. Install Ollama from [https://ollama.com/download](https://ollama.com/download).
2. Start the Ollama app, or run `ollama serve`.
3. Pull the model:

```bash
ollama pull qwen3:8b
ollama list
```

Full local notes, including the idle timeout and thinking flag, are in [`docs/OLLAMA.md`](docs/OLLAMA.md).

### 7. Run the application

```bash
# assignment mode, weather tools only
python -B server.py

# full tool set on the threaded server
python -B server.py --tool-set full

# the same runtime on the asyncio server
python -B server_async.py --tool-set full

# the course client
python -B client.py --port 51000

# the agent API with a local Ollama model, no key needed
python -B server_async.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b

# the agent API with a hosted OpenAI-compatible model
python -B server_async.py --tool-set agent --llm-provider openai --llm-model <a-tool-calling-model>

# the runtime as an official MCP server, after installing requirements-mcp.txt
python -B mcp_server.py --transport stdio --tool-set agent
```

Send a task:

```bash
curl -s localhost:51001/agent/tasks -d "{\"task\": \"What is the largest of 12, 47 and 30?\"}"
```

On Windows PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:51001/agent/tasks -ContentType application/json -Body '{"task":"What is the largest of 12, 47 and 30?"}'
```

The default `--agent-approval-mode required` denies write tools. Interactive approval needs `--agent-approval-mode interactive` and `AGENT_APPROVER_KEY`.

### 8. Run the deterministic tests

These commands do not need Ollama, a hosted key or the MCP SDK. A skip is not a pass. `unittest` reports skipped tests separately, for example `OK (skipped=34)`.

```bash
python -m unittest discover -s tests -t .
python -B -m agent.evaluation
```

Optional suites, which need extra packages or services:

```bash
# MCP bridge and official server interoperability. Skipped when the SDK, npx or mcp-server-fetch is missing
python -m unittest tests.test_mcp_bridge tests.test_mcp_external

# Real model tests. Skipped unless LLM_MODEL and a hosted key are set, or LLM_PROVIDER=ollama and LLM_MODEL are set
python -m unittest tests.test_live_provider
```

### 9. Run optional live Ollama evaluations

Live evaluation is optional and can take a long time on a CPU. A non-zero exit means some live scenarios failed. That is reported, not hidden.

```bash
python -B -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b --agent-timeout 900
```

To turn off qwen3 thinking:

```bash
python -B -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b --llm-reasoning-effort none --agent-timeout 900
```

## Quick start

The same commands as above, after the virtual environment is active:

```bash
python -B server.py --tool-set full
python -B server_async.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b
python -m unittest discover -s tests -t .
```

Client commands are JSON lines on stdin:

```json
{"op":"call","name":"analyse_readings","arguments":{"station_id":"AU01"}}
{"op":"call","name":"get_reading","arguments":{"station_id":"AU02"}}
{"op":"cancel","id":1}
{"op":"wait"}
```

## How a tool call flows

```mermaid
flowchart LR
  A[HTTP request] --> B[Framing and limits]
  B --> C[Auth and JSON-RPC validation]
  C --> D[Argument validation]
  D --> E[Scheduler queue]
  E --> F{Executor}
  F --> G[Thread pool]
  F --> H[Process pool]
  F --> I[Event loop]
  G --> J[Result or SSE stream]
  H --> J
  I --> J
```

1. The server reads one HTTP request (`runtime/http.py`) and parses the JSON body (`runtime/protocol.py`). Then it checks the API key, the JSON-RPC envelope, the tool name and the arguments.
2. `Runtime.admit` (`runtime/engine.py`) creates a lifecycle record and puts the request into the scheduler queue. If the queue is full, the client gets HTTP 503.
3. The connection waits for the scheduler to grant a slot. The threaded server blocks on the grant future. The asyncio server awaits a wrapped copy of the same future.
4. `Runtime.start` checks the overall deadline and any pending cancel, then hands the tool to the executor. Blocking tools go to the thread pool, CPU tools to the process pool and async tools to the event loop.
5. The connection waits for the result, a stop request or the execution limit, whichever comes first. Streaming calls send progress as it arrives and finish with the final result.
6. When the worker really finishes, its slot and stop flag are released, the lifecycle record moves to its final state and the metrics are updated. This happens exactly once per call.

## Deadlines

| Limit | Option | What happens when it runs out |
|---|---|---|
| Queue wait | `--queue-timeout`, or a shorter per-tool `queue_timeout` | The call leaves the queue without running. HTTP 503 with error -32002. State TIMED_OUT |
| Execution | `--execution-timeout`, or a shorter per-tool `timeout` | The tool is asked to stop. The client gets `isError: true` with "execution timed out". State TIMED_OUT once the worker stops |
| Overall | `--request-timeout`, measured from arrival | Caps both of the above. A call whose deadline passes while it waits is never started |

The tool sees its own deadline as `context.deadline` and `context.remaining()`. That deadline is the earlier of its execution limit and the overall deadline. CPU tools get the same values in their process context.

A timeout is never reported as a tool failure. Timeouts count as `timed_out` in the metrics, tool errors count as `failed`.

## Cancellation

A call can be stopped for four reasons. An explicit cancel, a disconnected client, an execution timeout or a server shutdown. What happens depends on where the call is.

| Where the call is | What happens |
|---|---|
| Waiting in the queue | It is removed from the queue straight away and marked CANCELLED. It never starts |
| Granted a slot but not started | `Runtime.start` sees the cancel, releases the slot and marks it CANCELLED. The tool never runs |
| Running in a thread or on the event loop | Its stop signal is set. On the asyncio server an async handler also gets its task cancelled. The client gets its reply straight away. The slot stays taken and the state stays RUNNING, with a `stopping` reason, until the tool actually returns |
| Running in a worker process | Its shared-memory stop flag is set. If the tool has not stopped after `--cancel-grace` seconds (2 by default), that one worker process is killed and a new worker is started in its place. The rest of the pool keeps running. The state becomes final, and the CPU slot is released, only after the process has stopped or been killed. A worker that crashes on its own fails its call with "worker process exited unexpectedly" and is replaced the same way |
| Streaming | No more progress is sent. An explicit cancel or a timeout ends the stream with a final error event and the chunked terminator. A disconnected client gets nothing more |

To cancel a call explicitly, send a JSON-RPC notification on any connection, with the same `X-Client-Id` as the call:

```json
{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}}
```

The server answers `202 Accepted` with an empty body, whether or not it found the call. The call itself then replies with `isError: true` and the text "request cancelled". A cancel that arrives after the call finished is ignored, so a call can never be both completed and cancelled.

## Shutdown

SIGTERM, Ctrl+Break or Ctrl+C start a graceful shutdown:

1. Stop accepting connections and requests.
2. Reject every queued call with HTTP 503 ("server is shutting down") and mark it CANCELLED.
3. Give running calls up to `--shutdown-grace` seconds (5 by default) to finish normally.
4. Ask the rest to stop. They reply "server is shutting down" with `isError: true`, streams get a final event, and CPU workers that ignore the stop flag are killed after `--cancel-grace`.
5. Shut down the thread pool and the process pool and close the remaining connections.

If a thread tool still ignores its stop signal after all that, the server logs how many calls are stuck and exits anyway with `os._exit`. Shutdown never waits forever.

On the asyncio server the signal handler only sets an event that the event loop is waiting on. The shutdown then runs as normal code on the loop. Raising an exception from inside the signal handler could land in the middle of the loop's own cleanup and leave it waiting forever, and that did happen on Linux before this change.

## Configuration

Both `server.py` and `server_async.py` accept the same options.

| Option | Default | Meaning |
|---|---|---|
| `--port` | 51000 threaded, 51001 async | Use 0 to pick a free port |
| `--tool-set` | `assignment` | `assignment` loads the weather tools, `full` adds the portfolio tools, `agent` adds the agent's data and document tools |
| `--max-concurrent` | 32 | Tool calls running at once, across all clients |
| `--max-per-client` | 8 | Tool calls running at once for one client |
| `--max-queue` | 256 | Calls allowed to wait for a slot |
| `--schedule-policy` | `fifo` | `fifo` or `round_robin` |
| `--queue-timeout` | 30 s | Longest wait for a slot |
| `--execution-timeout` | 3600 s | Server-wide cap on run time. Each tool can set a lower limit |
| `--request-timeout` | 3600 s | Overall deadline from arrival to result |
| `--cancel-grace` | 2 s | How long a stopped CPU tool gets before its worker process is killed |
| `--shutdown-grace` | 5 s | How long running calls get to finish when the server stops |
| `--max-connections` | 64 | Open connections allowed at once |
| `--idle-timeout` | 120 s | Close a connection that sends nothing |
| `--write-timeout` | 30 s | Close a connection that stops reading |
| `--thread-workers` | same as `--max-concurrent` | Size of the blocking thread pool |
| `--process-workers` | up to 4 | Size of the CPU process pool. Also the most CPU calls that can run at once |
| `--stream-buffer` | 64 | Progress updates held per stream before they are merged |
| `--plugin` | none | Module with a `register(registry)` function. Can be repeated |
| `--api-key` | none | It is better to set `RUNTIME_API_KEY` instead |
| `--log-level` | `WARNING` | `INFO` logs one JSON line per finished request |

When a key is set, clients send it as `X-API-Key: <key>` or `Authorization: Bearer <key>`.

A call can also ask for server-side timings by adding `"io.runtime/timing": true` to `params._meta`. The result then carries `_meta["io.runtime/timing"]` with `queue_ms`, `run_ms` and the job id. The benchmark uses this. Normal calls, including the assignment client's, never see it.

The agent options (`--llm-provider`, `--llm-model`, `--llm-base-url`, `--llm-api-key-env`, `--llm-timeout`, `--llm-reasoning-effort`, `--agent-max-iterations`, `--agent-max-tool-calls`, `--agent-concurrency`, `--agent-max-tasks`, `--agent-token-budget`, `--agent-timeout`, `--agent-max-retries`, `--agent-allow-tool`, `--agent-deny-tool`, `--agent-approval`, `--agent-approval-mode`, `--agent-approval-ttl`, `--mcp-server`, `--mcp-connect-timeout` and `--mcp-call-timeout`) are described in [`docs/AGENT_PLATFORM.md`](docs/AGENT_PLATFORM.md#configuration). With the default `--llm-provider none` they do nothing and the `/agent/tasks` routes do not exist. For a local model, see [`docs/OLLAMA.md`](docs/OLLAMA.md).

## Adding a tool

Write a module with a `register` function and load it with `--plugin`. `tools/example_plugin.py` is a working example.

```python
from runtime.registry import ToolDef

def shout(arguments, context):
    return {"text": arguments["text"].upper()}

def register(registry):
    registry.register(ToolDef(
        name="shout",
        description="Upper-case some text.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}},
                      "required": ["text"], "additionalProperties": False},
        category="blocking_io",
        handler=shout,
        timeout=5.0,
        max_concurrent=16,
    ))
```

```bash
python -B server.py --tool-set full --plugin my_tools
```

Pick the category that matches the work:

- `blocking_io` runs in the thread pool. It gets a `ToolContext` with `stop` (a `threading.Event`), `report_progress`, `deadline`, `remaining()` and `runtime_view`.
- `cpu` runs in a worker process. The handler must be a top-level function so it can be pickled. It gets a `ProcessContext` whose `stop` is a shared-memory flag with `is_set()` and `wait()`, plus `deadline` and `remaining()`. CPU tools cannot stream progress.
- `async_io` is an `async def` handler. It runs on the event loop of the asyncio server, or through `asyncio.run` in a worker thread on the threaded server.

`ToolDef` also takes `read_only` and `idempotent` (both `True` by default). Set `read_only=False` for a tool that changes something, so the agent asks for approval before using it and never retries it unless it is also idempotent.

Long-running tools should check `context.stop` now and then and raise `ToolCancelled` when it is set. A tool that raises `ValueError` or `ArithmeticError` gets a normal tool error (`isError: true`). Any other exception becomes a generic "tool failed unexpectedly" message, and its details only go to the server log.

## Tools in the full set

| Tool | Category | Notes |
|---|---|---|
| `get_reading`, `get_history`, `analyse_readings` | blocking | The assignment weather tools. Analysis streams progress |
| `fetch_remote_data` | async | Non-blocking simulated fetch |
| `query_database` | blocking | Simulated lookup with configurable latency |
| `get_system_info` | blocking | Platform, Python version, CPU count |
| `calculate_primes`, `matrix_multiply`, `hash_benchmark` | cpu | Run in worker processes and check their stop flag |
| `analyse_dataset`, `process_file`, `generate_report` | blocking | Stream progress |
| `simulate_failure` | blocking | Always fails |
| `simulate_timeout` | blocking | Sleeps. Its execution limit is 2 seconds |
| `simulate_slow_consumer` | blocking | Sends many progress events |
| `exclusive_task` | blocking | Only one runs at a time, and waits longer than 250 ms in the queue time out |
| `increment_counter` | blocking | Thread-safe shared counter. Marked as a write tool |
| `get_job_status` | blocking | Lifecycle state of a recent request by job id, including a `stopping` reason |
| `get_server_metrics` | blocking | Metrics snapshot, without keys, arguments or client ids |

The `agent` set has everything above plus a few tools that give an agent independent and dependent work:

| Tool | Category | Notes |
|---|---|---|
| `dataset_average`, `dataset_maximum` | blocking | Take a list of numbers |
| `check_database` | blocking | Simulated reachability check with a latency you choose |
| `read_document` | blocking | Reads `quarterly-report` or `incident-notes`. Other names fail |
| `analyse_text` | cpu | Word, sentence and common-word counts in a worker process |
| `save_note` | blocking | Stores a note in memory. A write tool, so the agent needs approval |

## Metrics

`get_server_metrics` returns one snapshot. Each section is copied under its own lock, so the numbers inside a section always agree with each other.

- `requests`: total, completed, failed, cancelled, timed out, rejected and terminated workers.
- `tools`: the same counts per tool, plus average, p50, p95, p99 and maximum execution time over the last 2000 calls.
- `latency_seconds`: queue wait, execution and total time across all tools.
- `scheduler`: current and peak queue size, current and peak running count, rejections because the queue was full, and running calls by tool, by pool and by client. Client ids are shown as short SHA-256 hashes.
- `executor`: active, completed and failed thread tasks and async tasks. For the process pool, the worker count, busy workers, pending jobs, completed and failed jobs, terminated and replaced workers. Utilisation is busy time divided by available worker time since startup.
- `streams`: streams by result, progress events sent and merged, and the highest number of buffered events seen in any stream.
- `agents` (only when the agent is on): tasks by final status, model requests, errors and retries, tool calls by outcome including rejected and unapproved ones, tokens, latency for model calls, tool calls and whole tasks, and tool calls and iterations per task.

## Tests

Deterministic suite, with no model and no MCP SDK required:

```bash
python -m unittest discover -s tests -t .
python -B -m unittest discover -s tests -t . -v
```

The verbose form prints `skipped` and the skip reason on each skipped test. The default form prints a summary such as `OK (skipped=N)`. A skipped test is not a pass.

There are 337 tests. Last clean-environment runs on Windows with Python 3.12.6:

| Where | Result | Time |
|---|---|---|
| No MCP SDK | 337 ran, 303 passed, 0 failed, 34 skipped (the SDK tests and the live provider tests) | 124.7 s |
| With `requirements-mcp.txt` and `mcp-server-fetch` in a venv | 337 ran, 333 passed, 0 failed, 4 skipped (the live provider tests) | 137.7 s |

Skipped tests are listed separately from passed tests. A skip is not a pass.

The mocked Ollama tests do not need Ollama to be running.

The suite also runs with `python -B -m unittest discover -s tests -v`. Servers are started in-process or as subprocesses on temporary ports. Tests wait on observable state (futures, counters, lifecycle records) instead of fixed sleeps wherever the behaviour allows it.

| File | What it checks |
|---|---|
| `test_scheduler.py` | Global, per-client, per-tool and CPU pool limits, a full queue, FIFO and round-robin order, withdrawing queued work, releasing twice, close, hashed client ids, and two stress tests that check the counters never go negative or past a limit |
| `test_lifecycle.py` | Legal and illegal transitions, cancel rules, races between final states, bounded history |
| `test_executor.py` | Thread pool bound and statistics, errors reaching the caller, async handlers on and off the event loop, the process context and its deadline, killing one worker without disturbing another, several workers killed at the same moment with duplicate kill requests, crashed workers, unpicklable results, pool shutdown, no worker process left after shutdown, the stop flag segment removed exactly once, and a subprocess check that the resource tracker reports no errors or leaks |
| `test_runtime.py` | The whole pipeline without networking. Success and failure, all three deadlines, a call never starting after its deadline, the tool seeing its real deadline, cancels while queued, between grant and start, while running in a thread and in a process, an uncooperative thread keeping its slot until it returns, an uncooperative process being killed and the pool healing, two CPU calls cancelled at once by six threads, a crashed CPU worker failing its call, CPU cancels racing completion, CPU limits, a 12-thread race test with random cancels and timeouts, and shutdown with queued, running, CPU and stuck work |
| `test_reliability.py` | Both servers over real sockets. Explicit cancel of a normal call, a stream and a stuck CPU call. Unknown cancels. Opt-in timings. Quick replies while the process pool is busy. A producer that finishes while the client is not reading, with the buffer peak checked. A client leaving while queued. Shutdown with queued, running, streaming and CPU work all at once |
| `test_metrics.py` | Percentiles, consistent snapshots while 8 threads write, stream buffer peak |
| `test_networking.py` | Both servers: reusing one connection, 30 concurrent clients, every HTTP and JSON-RPC error path, a request sent one byte at a time, idle timeout, connection limit, 503 when the queue is full, API key checks, no secrets in metrics |
| `test_streaming.py` | Coalescing progress, slow readers, a disconnect cancelling the tool, a stream timeout, reusing the connection after a stream, all on both servers |
| `test_process_cleanup.py` | Both servers exit with code 0 on a stop signal, and their worker processes disappear even when the server is killed outright. A CPU call that is running when Ctrl+Break or SIGTERM arrives gets a normal shutdown reply, not a crashed worker |
| `test_assignment_compat.py` | The original `client.py` against `server.py` and `server_async.py` in assignment mode: discover, list, calls, error mapping, progress, overlap, cancel and client timeout |
| `test_async_calls.py` | Cancelling an awaited runtime call while it is queued, between grant and start, and while running, with no leaked slot or lifecycle record |
| `test_agent.py` | The agent loop with a scripted model: answers, parallel calls that really overlap, `$ref` dependencies and their failures, cycles, unknown tools, invalid and malformed arguments, the allowlist, the denylist, approval, every budget and limit, retries only where safe, model errors, cancel and timeout cancelling runtime calls, per-tool limits still applying, the busy limit on concurrent tasks, the context window, redaction, the trace and metrics |
| `test_approval.py` | Approval ids, argument binding, expiry, rejection, duplicate decisions, cancel waking a waiter, and one-time consumption |
| `test_model_adapter.py` | The OpenAI-compatible adapter against a fake HTTP provider: request format, tool call parsing, streaming, usage, every error class, timeouts, the key never logged, plus the agent options and refusing a key on the command line |
| `test_agent_api.py` | `/agent/tasks` on both servers: JSON and streamed replies, lookup, cancel, a client leaving mid-stream, bad requests, the API key, agent metrics, `/mcp` still working and the routes being absent when the agent is off. Also that `approved_tools` cannot authorise a write, and that an approver key can approve or reject a pending write |
| `test_mcp_bridge.py` | Schema conversion everywhere. With the SDK installed: the official client against our server in process (both protocol eras), pagination, errors, progress and cancellation, the agent using a real MCP server over stdio and Streamable HTTP, and a server that dies mid-call |
| `test_evaluation.py` | The 38 evaluation scenarios pass, and the scoring catches a wrong tool and calls that did not overlap |
| `test_ollama_provider.py` | Ollama configuration, local base URL, model selection, missing server, missing model, tool-call parsing, multi-turn tool execution and provider errors, all against a mocked HTTP server |
| `test_mcp_external.py` | Official Filesystem and Fetch MCP servers, plus remote-tool trust checks. Skipped when the SDK or those servers are missing. A skip is not a pass |
| `test_live_provider.py` | Real model tasks. Skipped unless an API key and `LLM_MODEL` are set, or `LLM_PROVIDER=ollama` and `LLM_MODEL` are set. A local run against `qwen3:8b` passed all 4 tests in 958.5 s |

## Agent evaluation

`python -B -m agent.evaluation` runs 38 scenarios against the real runtime with a scripted model. Each one checks the final status, which tools ran, whether independent calls overlapped, whether dependencies ran in order and whether any call was unnecessary. With `--live` it uses the configured model instead and skips the checks a real model cannot be held to.

The table below is an earlier timing sample on Windows (Python 3.12.6). A later run still passed all 38 scenarios. The token counts come from the scripted model, so they only show that token accounting works. They say nothing about a real model's cost.

| Scenario | Result | Final status | Tool calls | Tokens | ms |
|---|---|---|---|---|---|
| single_tool | pass | completed | 1 | 30 | 5.91 |
| multiple_independent | pass | completed | 2 | 30 | 5.14 |
| dependent | pass | completed | 2 | 30 | 5.56 |
| invalid_tool_selection | pass | completed | 2 | 45 | 26.46 |
| invalid_arguments | pass | completed | 2 | 45 | 4.80 |
| tool_failure | pass | completed | 1 | 30 | 3.39 |
| tool_timeout | pass | completed | 1 | 30 | 1510.20 |
| agent_cancellation | pass | cancelled | 1 | 15 | 2.07 |
| maximum_iterations | pass | max_iterations | 3 | 45 | 11.01 |
| simultaneous_tasks | pass | completed | 4 | 120 | 13.71 |
| no_tool_required | pass | completed | 0 | 15 | 1.06 |
| incorrect_tool_then_correct | pass | completed | 2 | 45 | 6.15 |
| missing_arguments | pass | completed | 2 | 45 | 5.40 |
| invalid_argument_types | pass | completed | 2 | 45 | 5.28 |
| invalid_tool_name | pass | completed | 2 | 45 | 6.03 |
| mixed_parallel_and_dependent | pass | completed | 3 | 30 | 7.14 |
| multiple_dependency_levels | pass | completed | 2 | 45 | 6.94 |
| failed_dependency | pass | completed | 2 | 30 | 4.07 |
| denied_tool | pass | completed | 1 | 30 | 2.51 |
| allowlist_blocks_other_tools | pass | completed | 1 | 30 | 1.44 |
| write_requires_approval | pass | completed | 1 | 30 | 2.00 |
| untrusted_approved_tools | pass | completed | 1 | 30 | 1.89 |
| development_auto_approval | pass | completed | 1 | 30 | 3.79 |
| explicit_approver | pass | completed | 1 | 30 | 3.31 |
| expired_approval | pass | completed | 1 | 30 | 205.01 |
| modified_arguments_need_new_approval | pass | completed | 2 | 45 | 4.87 |
| iteration_budget_exceeded | pass | max_iterations | 2 | 30 | 4.52 |
| token_budget_exceeded | pass | budget_exceeded | 1 | 30 | 3.74 |
| time_budget_exceeded | pass | timed_out | 1 | 15 | 406.20 |
| tool_budget_exceeded | pass | budget_exceeded | 3 | 30 | 3.84 |
| provider_unavailable | pass | failed | 0 | 0 | 204.96 |
| invalid_model_response | pass | failed | 0 | 15 | 1.30 |
| mcp_server_disconnection | pass | completed | 1 | 30 | 1.67 |
| read_only_none_needed | pass | completed | 1 | 30 | 4.67 |
| two_independent_reads | pass | completed | 2 | 30 | 4.27 |
| malformed_dependency | pass | completed | 2 | 30 | 4.80 |
| unknown_dependency | pass | completed | 1 | 30 | 1.90 |
| tool_failure_then_recovery | pass | completed | 2 | 45 | 6.16 |

The latest deterministic run, in a clean virtual environment, passed all 38 scenarios and 273 of 273 checks, with no unnecessary calls. The extra checks cover whether tool results were used, whether the task stopped, and whether extra tools ran. That run reported tool selection accuracy 1.0, argument correctness 1.0, dependency execution accuracy 1.0, 6 expected policy refusals, average 2.289 iterations, average 1.553 tool calls, 860 input tokens, 430 output tokens, p50 2.48 ms and p95 226.08 ms. `tool_timeout` takes about 1.5 seconds because it waits for the runtime's execution limit on purpose.

A separate live run used the local Ollama model `qwen3:8b`, with no hosted API key. Command:

```bash
python -B -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b --agent-timeout 900
```

The earlier failure of `mixed_parallel_and_dependent` after 540.6 seconds with no tool calls was a non-streaming request timeout. After the Ollama adapter started streaming, that timeout did not recur in the later live runs. Live evaluation is still not consistently passing every scenario. See [Known Limitations](#known-limitations) and [`docs/VALIDATION_REPORT.md`](docs/VALIDATION_REPORT.md). Two thinking-on runs passed 11 of 12 and 9 of 12 scenarios. A thinking-off run passed 11 of 12. `mixed_parallel_and_dependent` still failed tool selection and dependency order. One thinking-on run also failed `tool_timeout` and timed out `two_independent_reads` at 900 seconds. These numbers describe `qwen3:8b` on this machine. They do not mean the model always picks the right tools. The default 300 second task timeout is often too short for this local model, which is why the live command raises `--agent-timeout`.

## Benchmarks

`bench/run_comparison.py` starts each server as a subprocess and runs `bench/load.py`, an asyncio load generator in its own process. Each virtual client has one persistent connection and sends its requests one after another. Every combination of server, scenario and client count gets one warm-up run and then three measured repeats. Client-side latency is measured from sending a request to reading its final byte. Queue wait and run time come from the server through the opt-in timing field.

| Scenario | Workload |
|---|---|
| A | One client, 40 sequential blocking lookups (20 ms each) |
| B | Blocking I/O lookups, 6 per client |
| C | CPU hashing (20,000 SHA-256 rounds) in the process pool, 3 per client |
| D | Streaming 10 progress events while the client reads slowly (5 ms per event) |
| E | Mixed: 70% I/O, 20% CPU, 10% streaming |
| F | 40% I/O, 15% failures, 10% execution timeouts (2 s), 15% queue timeouts on `exclusive_task`, 10% explicit cancels, 10% client disconnects mid-stream |

```bash
python -B bench/run_comparison.py                                   # full sweep, about 4 minutes
python -B bench/run_comparison.py --servers async,threaded          # change the order
python -B bench/run_comparison.py --scenarios B,C --concurrency 10,50 --repeats 5 --warmup 2
```

Each run writes `results.json` (every repeat, the machine and the configuration), `summary.csv` and `comparison.md` to its output folder. The JSON records the Python version, OS, processor, logical CPU count, memory, server options and load defaults.

### Measured results

Machine: Windows 11, Python 3.12.6, Intel Core Ultra laptop (22 logical CPUs, 31.4 GiB RAM). The load generator and the server ran on the same machine. Each figure is the mean of 3 repeats. Latency is client-side p95 in milliseconds.

These numbers are from the run in `bench/results/run2-async-first/`, made with nothing else running on the machine.

| Scenario | Clients | Threaded req/s | Async req/s | Threaded p95 | Async p95 |
|---|---|---|---|---|---|
| A sequential | 1 | 32.3 | 32.0 | 33 | 35 |
| B blocking I/O | 10 | 286 | 291 | 45 | 41 |
| B blocking I/O | 100 | 1326 | 1433 | 127 | 97 |
| C CPU | 1 | 58.6 | 58.0 | 19 | 21 |
| C CPU | 100 | 116 | 112 | 952 | 920 |
| D streaming | 100 | 246 | 254 | 421 | 378 |
| E mixed | 100 | 343 | 349 | 682 | 451 |
| F failures | 100 | 83.8 | 82.9 | 2019 | 2027 |

Every request in scenarios A to E succeeded on both servers. In scenario F, 474 of 1200 calls succeeded on both servers. The rest failed, timed out or were cancelled on purpose, and both servers reported the same count in every outcome category.

What the numbers show:

- The two servers perform about the same in every scenario. That is expected now, because the scheduling, execution and cancellation all happen in the shared runtime. Only the socket handling differs.
- A 20 ms simulated lookup takes about 31 ms per request because Windows sleep timers are coarse (15.6 ms steps).
- CPU throughput stops at about 110 to 120 requests per second with 4 worker processes. I measured the pool on its own, with no server in front, at 88 to 134 req/s for the same work, so that ceiling comes from the pool and this machine, not from the servers.
- Scenario F's p95 is about 2 seconds because 10% of its calls hit the 2 second execution limit on purpose.

How much to trust them: an earlier full run with the threaded server first (`bench/results/results.json`) disagreed in places by a factor of two or more. For example, threaded CPU at 10 clients was 270 req/s there and 113 req/s here. That run overlapped with other work on the machine, and this laptop's hybrid cores and power management make CPU-heavy numbers swing a lot. Treat differences under about 30% as noise and rerun on your own machine before drawing conclusions.

The first benchmark run of the project, before the stop-flag and disconnect-monitor changes described in `docs/`, is kept in `bench/results/before-fixes.json`.

## Project layout

```
client.py                 course client (unchanged from the assignment)
server.py                 threaded server entry point
server_async.py           asyncio server entry point
mcp_server.py             official MCP SDK server entry point (optional)
requirements-mcp.txt      the optional MCP SDK dependency
.env.example              local Ollama environment settings, with no API keys
app_support.py            course JSON-RPC helpers
agent/
  orchestrator.py         the agent loop, deadlines, cancellation, final status
  model_adapter.py        model interface, scripted test model, provider factory
  providers/              OpenAI-compatible adapter and the Ollama subclass
  planner.py              $ref dependencies, validation, cycle checks
  tool_selector.py        offered tools, unknown tool and argument checks
  execution_manager.py    runs planned calls on runtime or MCP backends in parallel
  policy.py               limits, allowlist, approval, budgets, safe retries
  approval.py             pending approvals bound to task, tool and arguments
  context_manager.py      conversation window, result trimming, redacted trace
  metrics.py              agent metrics section
  service.py              task registry, busy limit, cancel, history
  http_api.py             /agent/tasks and /agent/approvals API
  evaluation.py           the deterministic evaluation scenarios
mcp_bridge/
  server_adapter.py       exposes runtime tools through the official SDK
  client.py               uses tools from official MCP servers
  schema_adapter.py       converts tool definitions and results
runtime/
  engine.py               Runtime: admission, deadlines, cancellation, shutdown, outcomes
  scheduler.py            limits, bounded queue, FIFO and round-robin, invariant checks
  executor.py             thread pool, process pool and event loop dispatch
  process_pool.py         worker processes that can be killed and replaced one at a time
  stop_flags.py           shared-memory stop flags for worker processes
  lifecycle.py            states, transitions, job history
  streaming.py            bounded, coalescing progress channel
  metrics.py              counters, gauges, percentiles
  http.py                 request parsing, limits, response framing
  protocol.py             JSON-RPC validation, auth, routing, cancel notifications
  threaded_server.py      thread-per-connection server
  async_server.py         asyncio server
  config.py               command-line options
  bootstrap.py            builds a runtime (and the agent, when enabled) from options
  async_calls.py          awaitable runtime calls with cancellation
  schema.py               JSON Schema subset validation
tools/                    weather, portfolio, agent and example plugin tools
tests/                    unittest suite
bench/                    load generator and comparison runner
support/                  course files (not modified)
docs/                     design notes, architecture diagram, OLLAMA.md and VALIDATION_REPORT.md
```

## How it works (assignment path)

Two programs on one machine talk over TCP. The server loads the weather data once. The client reads JSON commands from stdin and prints JSON events.

Each call is a `POST /mcp` with a JSON-RPC message in the body. The server reads until it has the full headers and the full body, then routes the method. A normal result comes back as JSON with a `Content-Length`. An analysis call with a progress token comes back as a chunked `text/event-stream`, with progress events first and the final result last.

The client keeps a connection open after it has read a whole response and reuses it for the next call. Overlapping calls use extra connections because each connection carries one exchange at a time. Cancelling a call closes that call's connection. The server notices the close and stops only that analysis.
