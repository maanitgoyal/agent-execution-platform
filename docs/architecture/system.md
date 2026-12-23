# System architecture

This diagram is taken from the current implementation. It shows request and response flow for the optional agent path, the shared runtime, both model providers, and the optional MCP bridge. It does not add components that the code does not have.

The original `/mcp` teaching profile and the official MCP server in `mcp_server.py` still exist. The agent path is optional and stays off until `--llm-provider` is set.

## Request and response flow

Solid arrows are control flow. Dashed arrows are data returning to the caller or into a trace.

```mermaid
flowchart TB
    Client["HTTP client"]
    Threaded["Threaded server"]
    Async["Asyncio server"]
    Api["agent/http_api.py<br/>requester API key"]
    Service["agent/service.py<br/>task registry"]
    Loop["agent/orchestrator.py<br/>agent loop"]
    Ctx["Context construction"]
    Sel["Tool selection and allowlist"]
    Plan["Dependency planner"]
    Exec["Execution coordinator"]
    Policy["Allowlist, denylist, argument checks"]
    Approve{"Approval required?"}
    Approver["Approver identity<br/>X-Approver-Key"]
    ApprovalApi["GET/POST /agent/approvals"]
    Budgets["Call budget, token budget, timeouts"]
    Adapter["Model adapter"]
    LocalLLM["Local Ollama<br/>http://localhost:11434/v1"]
    HostedLLM["Hosted OpenAI-compatible API"]
    Runtime["Shared runtime<br/>scheduler and executors"]
    Threads["Thread pool"]
    Procs["Process pool"]
    EventLoop["Event loop"]
    Bridge["MCP client bridge"]
    Discover["Tool discovery"]
    Fs["Filesystem MCP server"]
    Fetch["Fetch MCP server"]
    Trace["Redacted execution trace"]
    Tests["unittest suite"]
    Det["Deterministic evaluation"]
    Live["Live LLM evaluation"]

    Client -->|"control"| Threaded
    Client -->|"control"| Async
    Threaded -->|"control: POST /agent/tasks"| Api
    Async -->|"control: POST /agent/tasks"| Api
    Api -->|"control"| Service
    Service -->|"control: start task"| Loop
    Loop -->|"control"| Ctx
    Loop -->|"control: window and offered tools"| Adapter
    Adapter -->|"control"| LocalLLM
    Adapter -->|"control"| HostedLLM
    LocalLLM -.->|"data: streamed reply"| Adapter
    HostedLLM -.->|"data: model reply"| Adapter
    Adapter -.->|"data"| Loop
    Loop -->|"control"| Sel
    Loop -->|"control"| Plan
    Plan -->|"control: independent and dependent calls"| Exec
    Exec -->|"control"| Policy
    Policy -->|"control"| Approve
    Approve -->|"yes"| Approver
    ApprovalApi -->|"control: approve or reject"| Approver
    Approver -->|"approved"| Budgets
    Approve -->|"no approval needed"| Budgets
    Approver -.->|"denied"| Loop
    Budgets -->|"control: local tool"| Runtime
    Runtime -->|"control"| Threads
    Runtime -->|"control"| Procs
    Runtime -->|"control"| EventLoop
    Budgets -->|"control: remote tool"| Bridge
    Bridge -->|"control: stdio"| Discover
    Discover -->|"control"| Fs
    Discover -->|"control"| Fetch
    Threads -.->|"data: tool result"| Loop
    Procs -.->|"data: tool result"| Loop
    EventLoop -.->|"data: tool result"| Loop
    Fs -.->|"data: tool result"| Bridge
    Fetch -.->|"data: tool result"| Bridge
    Bridge -.->|"data: tool result"| Loop
    Loop -.->|"data: final answer"| Client
    Loop -.->|"data"| Trace
    Tests -->|"control"| Det
    Det -->|"control: scripted model"| Loop
    Live -->|"control: real model"| Loop
```

## How one agent task runs

1. The client posts a task. The HTTP API checks the requester API key and creates a task id.
2. `AgentService` enforces the simultaneous-task limit and starts the orchestrator.
3. The loop builds context, offers the permitted tools, and calls the configured model. Local Ollama and a hosted OpenAI-compatible endpoint are separate providers. Ollama never receives an API key.
4. If the model returns text and no tool calls, that text is the final answer.
5. If the model asks for tools, the planner records explicit `$ref` dependencies. Independent calls run together. A dependent call waits for the call it references.
6. The execution manager checks the tool, the allowlist, the denylist and the arguments. A call that needs approval waits for the configured approver. Default mode `required` denies writes. Interactive mode needs a separate approver key on `/agent/approvals`. Development mode auto-approves and is opt-in.
7. An approved call then consumes the tool-call budget and runs under the remaining task timeout. Local tools enter the shared runtime, which uses the thread pool, process pool or event loop. Remote tools go through `McpToolBackend` over stdio after discovery.
8. Tool results, including refusals and errors, return to the agent loop as tool messages. The loop repeats until the model answers or a limit, timeout or cancel stops the task.
9. The redacted trace records the task, model requests, approvals, tool calls and final status. Deterministic evaluation drives the same loop with a scripted model. Live evaluation uses a real model and reports its own results.

## Providers

| Provider | Where it runs | Key | Notes |
|---|---|---|---|
| `ollama` | Local Ollama, default `http://localhost:11434/v1` | None | Streams every completion. `--llm-timeout` is an idle wait between chunks |
| `openai` | Hosted or other OpenAI-compatible Chat Completions endpoint | Read from `OPENAI_API_KEY` or the variable named by `--llm-api-key-env` | Uses a total request timeout unless the caller asks for streaming |

## Approval

Approval happens in `agent/execution_manager.py` after argument checks and before the tool is invoked. The requester cannot approve a write by sending `approved_tools`. Interactive decisions use `AGENT_APPROVER_KEY`, which must differ from the requester API key.

## MCP

`mcp_bridge/client.py` discovers remote tools and prefixes them as `<server>.<tool>`. The interoperability tests start the official Filesystem server with `npx -y @modelcontextprotocol/server-filesystem` on a temporary directory, and the official Fetch server with `mcp-server-fetch`. Both use stdio. Remote annotations are not trusted by default.

## Observability and evaluation

Each task keeps a redacted trace. Runtime metrics include an `agents` section when the agent is on. `python -m unittest discover -s tests -t .` runs the automated tests. `python -B -m agent.evaluation` runs the deterministic scenarios. Live evaluation is optional and is not treated as a substitute for the deterministic suite.
