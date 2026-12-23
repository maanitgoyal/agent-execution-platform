# Agent execution platform

This document describes the LLM agent layer that sits on top of the concurrent runtime. The agent turns a task written in plain English into tool calls, and every one of those calls runs through the same scheduler, executors, deadlines, cancellation and metrics as a normal `/mcp` request. The agent never creates threads, processes, pools or sockets of its own.

Everything here is optional. With no `--llm-provider`, the servers behave exactly as before and the agent routes do not exist.

## Architecture

A request and response view, including providers, approval checks and tool-result return, is in [`architecture/system.md`](architecture/system.md). The module map below shows which files own each part.

```mermaid
flowchart TB
    subgraph Clients
        HTTPClient["HTTP client<br/>POST /agent/tasks"]
        CourseClient["course client.py<br/>POST /mcp"]
        McpClient["official MCP client"]
    end

    subgraph Servers["existing servers"]
        Threaded["threaded_server.py"]
        Async["async_server.py"]
        McpServer["mcp_server.py<br/>official SDK, stdio or Streamable HTTP"]
    end

    subgraph Agent["agent/ (intelligence)"]
        Api["http_api.py<br/>routes, SSE events"]
        Service["service.py<br/>task registry, cancel, history"]
        Orch["orchestrator.py<br/>loop, deadline, retries"]
        Ctx["context_manager.py<br/>messages, trimming, trace"]
        Sel["tool_selector.py<br/>allowlist, validation"]
        Plan["planner.py<br/>$ref dependencies"]
        Exec["execution_manager.py<br/>concurrency, approval, budgets"]
        Policy["policy.py"]
        Model["model_adapter.py"]
        Provider["providers/openai_compat.py<br/>providers/ollama.py"]
    end

    subgraph Bridge["mcp_bridge/ (interop)"]
        Schema["schema_adapter.py"]
        SrvAdapter["server_adapter.py"]
        McpBackend["client.py<br/>McpToolBackend"]
    end

    subgraph Runtime["runtime/ (infrastructure, unchanged design)"]
        RunCall["async_calls.run_call"]
        Engine["engine.Runtime"]
        Scheduler["scheduler"]
        Executor["thread pool, process pool, event loop"]
        Metrics["metrics + agents section"]
    end

    External["external MCP servers"]
    LLM["OpenAI-compatible endpoint<br/>hosted or local"]

    HTTPClient --> Threaded & Async
    CourseClient --> Threaded & Async
    McpClient --> McpServer
    Threaded & Async --> Api --> Service --> Orch
    Orch --> Ctx & Sel & Plan & Exec & Model
    Model --> Provider --> LLM
    Exec --> Policy
    Exec -->|LocalRuntimeBackend| RunCall
    Exec -->|McpToolBackend| McpBackend --> External
    McpServer --> SrvAdapter --> RunCall
    Threaded & Async -->|/mcp| Engine
    RunCall --> Engine --> Scheduler --> Executor
    Engine --> Metrics
    Schema -.-> SrvAdapter & McpBackend & Exec
```

The split is deliberate. Everything under `agent/` decides *what* to run. Everything under `runtime/` decides *how* and *when* it runs. The only bridge between them is `runtime.async_calls.run_call`, which is the same coroutine the asyncio server uses for `/mcp` calls.

## How one task runs

1. `POST /agent/tasks` arrives. `http_api.py` checks the API key, validates the body and creates an `AgentRequest` with a task id such as `agt_3f9c1a2b4d5e`.
2. `service.py` checks the limit on simultaneous tasks, starts the orchestrator as an asyncio task and remembers it so it can be cancelled by id.
3. The orchestrator builds a context (system prompt plus the task), asks the tool selector which tools this task may see, and calls the model.
4. If the model answers with text and no tool calls, that is the final response.
5. If it asks for tool calls, the planner turns them into a plan. Each call is checked: the tool must exist and be permitted, and the arguments must be JSON that parsed. Explicit dependencies are found and validated.
6. The execution manager runs the plan. Independent calls start together. A dependent call waits for the call it references, takes the value it needs from that result, and is then validated against the tool's JSON schema. Write tools need approval. Every executed call uses up one call from the task's budget. Calls then go to a tool backend under a per-task concurrency limit.
7. Results, including errors, go back into the context as tool messages linked by call id. The loop repeats until the model answers, a limit is reached, the deadline passes or the task is cancelled.

The final answer only ever comes from the model after it has seen the real tool results. The orchestrator never makes up a result.

## Modules

| Module | Responsibility |
|---|---|
| `agent/models.py` | Provider-neutral data: `ToolSpec`, `ToolCallRequest`, `ModelReply`, `Message`, `Usage`, `ToolOutcome`, `AgentRequest`, `AgentResult` |
| `agent/model_adapter.py` | The `ModelAdapter` interface, `ModelError` with a kind and a retryable flag, the deterministic `ScriptedModel`, and the factory that picks a provider from config |
| `agent/providers/openai_compat.py` | Chat Completions over the standard library: encoding, tool name mapping, parsing, streaming deltas, usage, HTTP error classification |
| `agent/providers/ollama.py` | Ollama defaults, no API key, readiness check and clear local error messages. Reuses the OpenAI-compatible adapter |
| `agent/orchestrator.py` | The loop: iterations, model retries, overall deadline, cancellation, budgets and the final status |
| `agent/context_manager.py` | Per-task messages, context-window trimming by whole exchanges, result truncation, redacted trace |
| `agent/tool_selector.py` | Which tools the model sees and whether each requested call is acceptable. Driven only by tool metadata |
| `agent/planner.py` | Structural `$ref` dependencies, unknown references, cycles, duplicate ids, value extraction |
| `agent/execution_manager.py` | `ToolBackend` interface, `LocalRuntimeBackend`, concurrent batch execution, approval, budgets and safe retries |
| `agent/policy.py` | `AgentPolicy`, `Budget`, approval helpers and the retry rules |
| `agent/metrics.py` | Agent counters and latencies, published as `agents` in the runtime metrics |
| `agent/service.py` | Task registry, cancel by id, bounded history, building everything from config |
| `agent/http_api.py` | `/agent/tasks` routes and SSE streaming, shared by both servers |
| `agent/evaluation.py` | Ten scenarios with expected outcomes and measured checks |
| `mcp_bridge/schema_adapter.py` | Converts between `ToolDef`, MCP tool definitions and `ToolSpec`. Needs no SDK |
| `mcp_bridge/server_adapter.py` | Official SDK low-level `Server` that serves the registry and runs every call through `run_call` |
| `mcp_bridge/client.py` | `McpToolBackend`: an official SDK `Client` on its own event loop thread, used by the agent as a tool backend |
| `mcp_server.py` | Entry point for the SDK server over stdio or Streamable HTTP |
| `runtime/async_calls.py` | `run_call` and the asyncio waiting helpers, moved out of `async_server.py` so the agent and the SDK server can share them |
| `runtime/schema.py` | The argument validator, moved out of `registry.py` and extended with enums, nested objects, arrays and string lengths |
| `tools/agent_tools.py` | Small data and document tools for the `agent` tool set, including one write tool |

## API

The routes exist only when the server starts with an LLM provider. They use the same API key as `/mcp` when one is set.

### Start a task

```http
POST /agent/tasks
Content-Type: application/json

{"task": "Read the incident-notes document and count its sentences.",
 "model": "optional override",
 "max_iterations": 4,
 "approved_tools": ["save_note"],
 "stream": false}
```

Only `task` is required. `max_iterations` can lower the configured limit but never raise it. `approved_tools` is still accepted so old clients do not get a 400, but it is untrusted and never counts as approval.

The response:

```json
{"task_id": "agt_3f9c1a2b4d5e",
 "status": "completed",
 "final_response": "The incident notes have 4 sentences.",
 "iterations": 3,
 "tool_calls": [
   {"call_id": "call_1", "tool": "read_document", "iteration": 1, "status": "success",
    "duration_seconds": 0.0021, "attempts": 1, "job_id": "5c0e..."},
   {"call_id": "call_2", "tool": "analyse_text", "iteration": 2, "status": "success",
    "duration_seconds": 0.0153, "attempts": 1, "job_id": "a91f..."}],
 "duration_seconds": 2.418,
 "usage": {"input_tokens": 1834, "output_tokens": 96, "total_tokens": 1930},
 "error": ""}
```

Statuses are `completed`, `failed`, `cancelled`, `timed_out`, `max_iterations` and `budget_exceeded`. Tool call statuses include the runtime outcomes (`success`, `tool_error`, `timeout`, `cancelled`, `rejected`, `queue_timeout`) and the agent's own refusals (`unknown_tool`, `not_permitted`, `invalid_arguments`, `approval_denied`, `budget_exceeded`, `invalid_dependency`, `dependency_failed`, `duplicate_call_id`). The summary never contains argument values.

### Stream a task

Send `"stream": true` or `Accept: text/event-stream`. The response is a chunked SSE stream with these events, each carrying the task id: `task_started`, `model_request`, `model_response`, `model_error`, `tool_selected`, `tool_started`, `tool_progress`, `tool_retrying`, `tool_completed`, `approval_required`, `text_delta` and finally `final_response`, which carries the same summary as above. Events carry tool names, call ids, statuses, timings and token counts. They never carry arguments, API keys or prompts.

### Look up and cancel

- `GET /agent/tasks/<task_id>` returns the summary and the redacted trace of a recent task, or `{"status": "running", "trace": [...]}` while it runs. The last 200 tasks are kept in memory.
- `POST /agent/tasks/<task_id>/cancel` returns 202 and cancels the task and every tool call it has in flight. The runtime records those calls as cancelled.
- Closing the connection during a task cancels it in the same way.

### Approvals

Write tools do not run until an authorised approver decides. The default mode is `required`, which denies a write instead of trusting the requester. `interactive` creates a pending record and waits. `development` auto-approves writes and is only for local experiments.

Approval records live in memory. They disappear when the process restarts. The store is a class so a later persistent store can replace it. No database was added.

- `GET /agent/approvals` lists pending approvals.
- `GET /agent/approvals/<approval_id>` returns one record, including the proposed arguments.
- `POST /agent/approvals/<approval_id>/approve` approves that exact task, tool and argument set.
- `POST /agent/approvals/<approval_id>/reject` rejects it.

These routes need `--agent-approval-mode interactive` and a key in `AGENT_APPROVER_KEY` (or the name given by `--agent-approver-key-env`). Send the key as `X-Approver-Key` or `Authorization: Approver <key>`. The requester API key is not enough. If the approver key is missing, or is the same as the API key, the routes refuse the decision. There is no user directory here, so this shared approver key is the production boundary until a real identity system is added. Approval ids are random. Expired, rejected, cancelled and already decided records cannot be used to run a tool. If the model later changes the arguments, the old approval does not match and a new decision is required.

Errors are plain JSON: 400 for a bad body, 401 for a missing key, 403 when approval decisions are not enabled, 404 for an unknown task or approval, 409 for a duplicate or cancelled decision, 410 for an expired approval, 503 when the task limit is reached.

## LLM integration

The model adapter interface is one method:

```python
async def complete(messages, tools, model=None, on_text=None, timeout=None) -> ModelReply
```

`messages` and `tools` are provider-neutral. The adapter returns text, structured tool calls, token usage and a finish reason, or raises `ModelError` with a kind (`auth`, `rate_limit`, `timeout`, `connection`, `server`, `bad_request`, `context_length`, `invalid_response`). `rate_limit`, `timeout`, `connection` and `server` are retried with backoff. The others (including `model_not_found` from Ollama) fail the task straight away.

`providers/openai_compat.py` speaks the Chat Completions format, so it works with hosted providers and with local servers that expose the same API (for example vLLM or LM Studio) through `--llm-base-url`. `providers/ollama.py` is a small subclass of it for Ollama (`--llm-provider ollama`). It sends the same requests but never sends an API key, defaults to `http://localhost:11434/v1`, checks at startup that Ollama is running and has the model, and turns Ollama's errors into clear messages. The setup is in [OLLAMA.md](OLLAMA.md). It uses only the standard library. Tool names are mapped to the characters that API accepts and mapped back on the way in, so names like `crm.lookup` work. Malformed argument JSON from the model becomes a rejected call that the model is told about, not a crash. Streaming is used when the caller asked for streamed text.

Adding another provider means writing one class with `complete` and adding it to `build_model_adapter`. Nothing else knows any provider's wire format.

The API key is read from the environment variable named by `--llm-api-key-env` (default `OPENAI_API_KEY`). It is never a command-line value. `--llm-api-key` exists only to refuse with a clear message. The key is never logged, never put in errors or metrics and never sent to anyone except the configured endpoint.

## Parallel execution and dependencies

All tool calls in one model reply are treated as independent unless one of them says otherwise. A call says it needs another call's result by using a reference object as an argument value:

```json
{"id": "count", "name": "analyse_text", "arguments": {"text": {"$ref": "read", "path": "text"}}}
```

The planner finds references by walking the argument structure. It never guesses from names or wording. A reference to an id that is not in the same reply, a cycle (including a call referring to itself) or a duplicate call id makes that call fail with a clear status before anything runs. Other calls in the reply are unaffected. If the referenced call fails, the dependent call is skipped with `dependency_failed`. If the path does not exist in the result, it fails with `invalid_dependency`. Schema validation runs after the value is filled in, so a dependent call is checked exactly like any other.

Dependencies across iterations need nothing special. The model sees the earlier result and writes the value into its next call.

Limits stack. A task can run at most `--agent-concurrency` calls at once. Every call still passes the runtime's global, per-client and per-tool limits, because it goes through the scheduler like any other request. Agent calls use the HTTP caller's client id (the `X-Client-Id` header or the connection), so an agent cannot get around a client's fair share. Runtime request ids are `<task id>/<call id>`, which links every runtime job back to its agent task.

## Policies

`AgentPolicy` is built from config and enforced by the execution manager, so nothing the model writes can change it.

- **Unknown tools** are rejected before anything runs.
- **Allowlist and denylist**: `--agent-allow-tool` restricts the tools the model is shown and the tools it may call. `--agent-deny-tool` hides a tool even if it would otherwise be allowed. Asking for a hidden tool gets `not_permitted`.
- **Validation**: every call is checked against the tool's JSON schema. Invalid calls never reach the runtime, and the model receives the exact error.
- **Read-only and write tools**: `ToolDef` now has `read_only` and `idempotent`. Write tools need approval by default (`--agent-approval writes`). The LLM cannot approve its own calls. An in-process callback can still approve when trusted code calls `AgentService.run`. HTTP callers cannot approve by listing tool names. `--agent-approval-mode development` auto-approves and must stay opt-in. `all` and `none` are also available for the approval requirement itself.
- **Budgets**: iterations, tool calls, overall time and tokens (`--agent-token-budget`, 0 means no limit) per task, plus concurrent calls per task and simultaneous tasks per server. Usage is recorded as soon as a model reply arrives. If that reply crosses the token budget, its new tool calls are not executed, the task ends as `budget_exceeded`, and earlier successful calls stay in the trace. If a provider omits usage, the platform estimates tokens from the request and reply. That estimate is not an exact count.
- **Timeouts**: `--agent-timeout` is the whole task. `--llm-timeout` is one model request. Each local tool still has its own runtime timeout. `--mcp-connect-timeout` and `--mcp-call-timeout` bound MCP connection and invocation. A retry does not start if its backoff would pass the task deadline.
- **Retries**: only for `rejected`, `queue_timeout` and `connection`, and only for tools that are read-only or idempotent. Backoff doubles from 0.2 s up to 2 s. Nothing is retried after a tool error, a timeout or a cancel, and no retry starts if the backoff would pass the task deadline.
- **Remote tools** from other MCP servers are treated as write tools unless the backend is created with `trust_annotations=True`. The spec says tool annotations are hints and must not be trusted from servers you do not trust.

## Context and observability

Each task has its own `AgentContext`. Nothing is shared between tasks. The context keeps the system prompt, the task, every model reply and every tool result tied to its call id. Before each model call it builds a window. If the conversation is over the message, character or estimated token limit, whole old exchanges (an assistant message with all of its tool results) are dropped and replaced by a note that keeps call ids, tool names, identifiers and numbers. The latest user request and the latest complete turn stay. Tool results are never left without their assistant call. The window also reserves tokens for the model reply and counts tool definitions. If even that minimum cannot fit, the task fails with a clear error. Character counts are not treated as token counts. Older turns are not sent to a second model for summarising.

The trace records each event with a time offset. It includes the task id, provider, model, model duration, token counts, tool name, tool duration, queue time, run time, approval status, dependency list, retries and final status. MCP calls record communication time as run time. Tool arguments in the trace are redacted: keys that look like passwords, secrets, tokens, API keys, credentials or cookies become `[redacted]`, and long strings are shortened. Model requests are numbered `<task id>.m1`, `.m2` and so on, so the chain from task to model requests to tool calls to runtime jobs to final response can be followed from one record.

`get_server_metrics` and the runtime metrics snapshot gain an `agents` section:

- tasks: total, active, completed, failed, cancelled, timed out, max iterations, budget exceeded, rejected
- model requests: total, errors, retries
- tool calls: total, succeeded, failed, retries, unknown tool, not permitted, invalid arguments, approval denied, dependency errors
- tokens
- latency summaries (average, p50, p95, p99, max) for model calls, tool calls and whole tasks
- tool calls per task and iterations per task

The existing sections are unchanged.

## MCP interoperability

The original `/mcp` endpoint is still the course's teaching profile and is still described as MCP-inspired. Real interoperability comes from `mcp_bridge/`, which uses the official MCP Python SDK (`mcp` 2.4.0, Python 3.11 or newer) and is optional.

I checked each behaviour below against the 2026-07-28 specification and the SDK, and each one has a test that uses the SDK's own client:

| Behaviour | Status | How it was checked |
|---|---|---|
| Current protocol (2026-07-28, `server/discover`, per-request metadata) | Works | SDK client in `auto` mode negotiates 2026-07-28 |
| Legacy handshake (`initialize`, 2025-11-25) | Works | SDK client in `legacy` mode |
| `tools/list` with cursor pagination | Works | Pages of 3 and 4 tools, every tool found once |
| Invalid cursor | JSON-RPC -32602 | Test |
| `tools/call` results with `content` and `structuredContent` | Works | Test |
| Tool execution errors and invalid arguments as `isError: true` results | Works | Test |
| Unknown tool as JSON-RPC -32602 | Works | Test |
| Tool annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) | Sent by our server, untrusted by our client by default | Test |
| Progress notifications | Works | `process_file` progress reaches the client callback in order |
| Cancellation (`notifications/cancelled`) | Works, the runtime call is cancelled | Test on the server and through the agent client |
| stdio transport | Works | `mcp_server.py --transport stdio` as a subprocess |
| Streamable HTTP transport | Works for a modern client | `mcp_server.py --transport http` as a subprocess |
| Server disappearing mid-session | Reported as a `connection` failure, no hang | Server process killed during the test |
| Discovery refresh and reconnect | Available on the client | Refresh reloads the tool list. A later call can reconnect if the session has ended |
| Duplicate remote tool names | First definition kept | Later copies of the same name are ignored |
| Malformed remote results | Reported as `protocol_error` | Unreadable or non-list content is rejected |

Not implemented: resources, prompts, sampling, elicitation, roots, completions, logging, tasks, output schemas, `listChanged` notifications, `InputRequiredResult`, OAuth and the `Mcp-Param` headers beyond what the SDK does by itself. I did not run an independent conformance suite, so none of this is a claim of full MCP compliance. It is a tools-only server and client built on the official SDK, tested with that SDK.

Remote tools appear to the agent as `<server name>.<tool name>` so names from different servers cannot clash.

## Configuration

All options live in `runtime/config.py` next to the existing ones.

| Option | Default | Meaning |
|---|---|---|
| `--llm-provider` | `none` | `openai` (any OpenAI-compatible endpoint) or `ollama` (local, no key) turns the agent on |
| `--llm-model` | `$LLM_MODEL` | Required when a provider is set |
| `--llm-base-url` | openai: `$LLM_BASE_URL` or the OpenAI URL. ollama: `http://localhost:11434/v1` | Ollama ignores `$LLM_BASE_URL`, so a hosted URL set for openai is never used by mistake |
| `--llm-api-key-env` | `OPENAI_API_KEY` | Name of the variable holding the key. Not used by ollama |
| `--llm-timeout` | 60 s for openai, 180 s for ollama | Per model request |
| `--llm-reasoning-effort` | not sent | `none`, `low`, `medium` or `high`, sent as `reasoning_effort`. `none` turns off qwen3 thinking on Ollama |
| `--agent-max-iterations` | 8 | Model turns per task |
| `--agent-max-tool-calls` | 20 | Executed tool calls per task |
| `--agent-concurrency` | 4 | Tool calls one task may run at once |
| `--agent-max-tasks` | 8 | Simultaneous tasks per server |
| `--agent-token-budget` | 0 | Tokens per task, 0 for no limit |
| `--agent-timeout` | 300 s | Whole task |
| `--agent-max-retries` | 2 | Safe retries per tool call |
| `--agent-allow-tool` | all | Repeat to build an allowlist |
| `--agent-deny-tool` | none | Repeat to deny a tool |
| `--agent-approval` | `writes` | `writes`, `all` or `none` |
| `--agent-approval-mode` | `required` | `required`, `interactive` or `development` |
| `--agent-approval-ttl` | 120 s | How long a pending approval stays open |
| `--agent-approver-key-env` | `AGENT_APPROVER_KEY` | Environment variable for the approver key. Not the requester API key |
| `--agent-context-tokens` | 6000 | Estimated tokens kept for one model request |
| `--agent-reserve-output-tokens` | 512 | Estimated tokens reserved for the reply |
| `--mcp-server` | none | `name=http://host/mcp` or `name=stdio:command args`, repeatable. Needs the SDK |
| `--mcp-connect-timeout` | 30 s | MCP connection |
| `--mcp-call-timeout` | 300 s | One MCP tool call |

```bash
export OPENAI_API_KEY=...            # never on the command line
python -B server_async.py --tool-set agent --llm-provider openai --llm-model gpt-4.1-mini

curl -s localhost:51001/agent/tasks -d '{"task": "What is the largest of 12, 47 and 30?"}'
curl -sN localhost:51001/agent/tasks -d '{"task": "Read incident-notes and count its words.", "stream": true}'

# a local model through Ollama (see OLLAMA.md)
python -B server.py --tool-set agent --llm-provider ollama --llm-model qwen3:8b

# the runtime as an official MCP server (needs: pip install -r requirements-mcp.txt)
python -B mcp_server.py --transport stdio --tool-set agent
python -B mcp_server.py --transport http --port 51002
```

The model name above is only an example. Use any model your provider serves that supports tool calling.

## Evaluation

`python -B -m agent.evaluation` runs 38 deterministic scenarios covering tool selection, argument checks, parallel and dependent calls, approval and permission failures, budgets, provider errors, MCP disconnection and cancellation. Each scenario has an expected status and expected tools, and the runner checks status, tool selection, argument validity, observed failures and recovery. Depending on the scenario it also checks real overlap of tool calls in the trace, dependency order and task isolation. The summary reports success rate, tool selection accuracy, argument correctness, unnecessary calls, dependency accuracy, policy violation count, average iterations and tool calls, input and output tokens, p50 and p95 latency, and failure and timeout rates.

Deterministic mode drives every scenario with a scripted model. That measures the platform: routing, validation, concurrency, dependencies, cancellation, limits and recovery. It does not measure a model, and its token counts are the scripted model's fixed 10 input and 5 output tokens per reply. Live mode (`--live`) sends the live scenarios to a real model and skips the ones that can only be forced with a script. Hosted live mode needs a key. Local live mode uses `--llm-provider ollama` and needs no key. Live results describe that model on that run only.

After the Ollama adapter was changed to stream, two live runs with thinking left on passed 11/12 and 9/12 scenarios. A thinking-off run passed 11/12. `mixed_parallel_and_dependent` still failed tool selection and dependency order. One thinking-on run also failed `tool_timeout` and timed out `two_independent_reads` at the 900 second task limit. The earlier 540 second failure with no tool calls was a non-streaming request timeout. Details are in [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md). These runs describe `qwen3:8b` on this machine. They do not show that the model always chooses the right tools.

The measured deterministic results are in the README.

## Limitations

- The agent API runs one task per request. On the threaded server each agent request gets its own event loop in its connection thread.
- Context token limits are estimates. They are not a provider tokenizer.
- Remote MCP schemas are checked with the same small validator as local tools. Keywords it does not know (for example `$ref`, `anyOf`, `pattern`) are ignored, and the remote server stays the final authority.
- Task history, traces and approvals live in memory. They disappear on restart.
- Interactive approval uses one shared approver key. It is not a full user identity system. Development auto-approval is insecure and opt-in.
- There is no protection against a model repeating the same successful call. The iteration and tool call budgets are what stop a looping model.
- The hosted adapter speaks one wire format, OpenAI-compatible Chat Completions. Ollama is a thin local subclass of that adapter, not a second orchestrator.
- Ollama's default context window on this machine was 4096 tokens. The first agent turn with the full tool list fitted, but a long conversation can grow past it. Raise `OLLAMA_CONTEXT_LENGTH` for longer tasks.
- qwen3 thinking is on by default. `--llm-reasoning-effort none` turns it off. For Ollama, `--llm-timeout` is the idle wait between streamed chunks.
- A local CPU model can take minutes per task. The default agent timeout of 300 seconds can be too short for that.
