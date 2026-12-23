# Validation report

This report records the live reliability, MCP interoperability and performance work done on this machine. Numbers below were measured. They are not targets.

Machine: Windows, Python 3.12.6, Ollama `qwen3:8b` digest `500a1f067a9f`, context length 4096, CPU runner.

## A. Reliability

### Root cause of the failed live scenario

`mixed_parallel_and_dependent` failed after 540.6 seconds with no tool calls and no recorded tokens because the first model request never returned a body.

The failure stage was model inference, not context construction, schema construction, tool extraction or the agent loop.

Evidence:

- Isolated reproduction with the original settings timed out the first request at 180.0061 seconds. The retry succeeded in 160.2487 seconds.
- A 600 second request timeout still expired on the first request at 600.0113 seconds. The retry then finished in 93.1879 seconds.
- A streamed copy of the same first turn produced the first chunk after 1.001 seconds, 2242 chunks, a maximum gap of 8.737 seconds, and finished in 559.706 seconds with 1646 input tokens and 2322 output tokens.
- Missing token counts meant that no successful reply was recorded. They did not mean the model generated nothing.
- Closing a timed-out client request did not block the next short request. A follow-up completed in 2.06 seconds.

Live evaluation did not stream. The HTTP timeout therefore applied to the whole generation. Qwen3 thinking on this CPU often needs more than 180 seconds, and sometimes more than 600 seconds, while tokens continue to arrive. After two retries the task could end with no recorded reply.

### Exact fix

The Ollama adapter now streams every completion. `--llm-timeout` is an idle limit between streamed chunks, not a cap on total generation. The orchestrator waits for the remaining task time when the provider uses an idle timeout. The adapter still aborts the HTTP response on timeout or cancellation.

This does not change the hosted OpenAI-compatible adapter. That adapter still uses a total request timeout unless the caller asks for streaming.

### Repeatability

`mixed_parallel_and_dependent` after the fix, thinking left on:

| Run | Status | Duration | Tokens | Tool outcome | Evaluation |
|---|---|---|---|---|---|
| Isolated rerun 1 | completed | 652.3 s | 5757 | read and maximum succeeded, analyse_text used `$ref` `1` | failed tool_selection and dependency_order |
| Isolated rerun 2 | completed | 279.2 s | 4188 | read and maximum only | failed tool_selection and dependency_order |
| Full live evaluation 1 | completed | 410.5 s | 5136 | 2 calls | failed tool_selection and dependency_order |
| Full live evaluation 2 | completed | 116.1 s | 3918 | 2 calls | failed tool_selection and dependency_order |

The 540 second timeout with no tokens did not recur in these post-fix runs. The scenario still failed the model-quality checks. One completed request took 574 seconds, which the old 180 second total timeout would have aborted.

### Full live evaluation

Command:

```bash
python -B -m agent.evaluation --live --llm-provider ollama --llm-model qwen3:8b --agent-timeout 900
```

| Run | Thinking | Passed | Checks | Tokens | Duration | Failures |
|---|---|---|---|---|---|---|
| 1 | default on | 11/12 | 82/84 | 59543 | 2057.3 s | mixed_parallel_and_dependent: tool_selection, dependency_order |
| 2 | default on | 9/12 | 80/84 | 55491 | 3157.1 s | tool_timeout: failure_observed. mixed_parallel_and_dependent: tool_selection, dependency_order. two_independent_reads: timed_out after 900.0 s |
| 3 | `--llm-reasoning-effort none` | 11/12 | 82/84 | 49875 | 359.1 s | mixed_parallel_and_dependent: tool_selection, dependency_order |

Not every scenario passed. The live suite is not reliable enough to claim a full pass.

Thinking disabled was faster on this machine. It still failed `mixed_parallel_and_dependent`. Speed alone is not a reason to change the default.

Machine-readable reports are in `bench/results/live/`.

## B. MCP interoperability

This is not a claim of complete MCP compliance. The bridge covers tools only.

| Server | How it was started | Transport | Protocol seen | Tools discovered |
|---|---|---|---|---|
| Official Filesystem server | `npx -y @modelcontextprotocol/server-filesystem` on a temporary directory | stdio | 2025-11-25 | read_file, read_text_file, read_media_file, read_multiple_files, write_file, edit_file, create_directory, list_directory, list_directory_with_sizes, directory_tree, move_file, search_files, get_file_info, list_allowed_directories |
| Official Fetch server | `mcp-server-fetch` from the project venv | stdio | 2026-07-28 | fetch |

Filesystem tests used a dedicated temporary directory only. They covered discovery, schema retrieval, listing, reading, creating, writing, a missing path, a path outside the allowed directory, write approval under the default policy, and disconnect.

Fetch tests covered discovery, `https://example.com`, an invalid URL, a 404 page, a loopback URL refused by the server, a short timeout argument, and disconnect.

Security results:

- Remote descriptions are truncated and treated as untrusted text.
- Remote annotations are not trusted unless explicitly enabled. Discovered tools stay approval-gated.
- A remote write was denied by the default approval policy and the file was not created.
- A colliding local tool name kept the first registered backend.
- A backend exception became a tool error and did not crash the agent.
- After `close()`, a later call returned a connection error instead of raising.

Limitations:

- The Filesystem README asks for Node.js 24. This machine ran the published npx package on Node.js 22.19.0. That combination worked here. It is not the documented requirement.
- Delete tools were not in the discovered Filesystem tool list.
- The client does not advertise Roots, so the Filesystem server used the command-line directory.
- Prompts, resources, sampling and OAuth were not tested.
- Fetch refused `http://127.0.0.1/` because private addresses are blocked by default.

The interoperability tests are in `tests/test_mcp_external.py`. They passed on the venv with the SDK installed: 33 tests including the existing bridge tests.

## C. Performance

### Runtime-only

Workload: `query_database` with a 20 ms delay, 4 requests per client, no model. Results are in `bench/results/runtime-clients/`.

| Server | Clients | req/s | p50 ms | p95 ms | p99 ms | queue p95 ms | run p95 ms | errors |
|---|---|---|---|---|---|---|---|---|
| threaded | 1 | 29.9 | 36.13 | 36.33 | 36.33 | 0.5 | 34.45 | 0 |
| threaded | 10 | 237.45 | 34.14 | 64.18 | 69.61 | 2.51 | 33.37 | 0 |
| threaded | 25 | 414.27 | 33.65 | 93.93 | 97.45 | 2.57 | 42.04 | 0 |
| threaded | 50 | 759.37 | 46.74 | 100.03 | 103.82 | 4.96 | 60.27 | 0 |
| threaded | 100 | 969.95 | 74.34 | 153.64 | 192.81 | 49.31 | 58.03 | 0 |
| async | 1 | 31.07 | 31.54 | 35.4 | 35.4 | 0.29 | 32.57 | 0 |
| async | 10 | 187.92 | 42.67 | 82.53 | 83.1 | 4.36 | 76.86 | 0 |
| async | 25 | 548.25 | 34.46 | 66.32 | 70.19 | 8.06 | 43.89 | 0 |
| async | 50 | 372.45 | 85.64 | 181.64 | 220.49 | 45.28 | 79.18 | 0 |
| async | 100 | 363.44 | 251.21 | 465.39 | 491.73 | 412.18 | 92.05 | 0 |

Every request succeeded. On this run the asyncio server was slower at 50 and 100 clients, with a large queue wait. That is one measurement on a busy laptop, not a general ranking.

CPU utilisation percent was not measured. Process CPU seconds and RSS were captured only on some runs, so they are omitted from the comparison table.

### Agent benchmarks

These used a scripted model, so they measure orchestration, not qwen3.

| Case | Wall seconds | Success |
|---|---|---|
| Single tool | 0.0047 | 1.0 |
| Three independent tools | 0.2128 | 1.0 |
| Three sequential tools | 0.0087 | 1.0 |
| Mixed independent and dependent | 0.0067 | 1.0 |
| Five simultaneous tasks | 0.0149 | 1.0 |
| Ten simultaneous tasks | 0.0339 | 1.0 |
| Tool failure and recovery | 0.0040 | 1.0 |

### Parallelism

Two `check_database` calls with a 400 ms delay:

- sequential: 0.8179 s, no overlap
- parallel: 0.4154 s, one overlapping pair
- measured ratio: 1.969

The dependent pair started `analyse_text` only after `read_document` completed.

### Model comparison

Same 12 live scenarios:

| Configuration | Passed | Checks | Tokens | Duration | Tool selection accuracy |
|---|---|---|---|---|---|
| thinking default, run 1 | 11/12 | 82/84 | 59543 | 2057.3 s | 0.917 |
| thinking default, run 2 | 9/12 | 80/84 | 55491 | 3157.1 s | 0.917 |
| thinking off | 11/12 | 82/84 | 49875 | 359.1 s | 0.917 |

Thinking off was faster. It did not raise the pass count above the better thinking-on run, and it still failed the mixed scenario.

## D. Engineering

### Files changed

- `agent/providers/ollama.py`
- `agent/providers/openai_compat.py`
- `agent/model_adapter.py`
- `agent/models.py`
- `agent/orchestrator.py`
- `agent/execution_manager.py`
- `agent/evaluation.py`
- `agent/http_api.py`
- `mcp_bridge/client.py`
- `tests/test_agent.py`
- `tests/test_ollama_provider.py`
- `tests/test_model_adapter.py`
- `tests/test_mcp_external.py`
- `bench/runtime_clients.py`
- `bench/agent_runtime.py`
- `docs/OLLAMA.md`
- `docs/AGENT_PLATFORM.md`
- `docs/VALIDATION_REPORT.md`
- `README.md`

### Architecture

The orchestrator, planner, policy engine and runtime pipeline were kept. The reliability fix is in the Ollama adapter and the model-request wait. Trace events were added. The MCP client now treats a closed backend as disconnected.

### Tests

Added idle-timeout streaming tests, expanded evaluation checks, and official MCP interoperability tests. Existing tests were not deleted or weakened.

### Regression

| Suite | Result |
|---|---|
| Deterministic evaluation | 38/38 scenarios, 273/273 checks |
| Unit tests without MCP SDK | 336 ran, 302 passed, 34 skipped |
| Unit tests with MCP SDK | 336 ran, 332 passed, 4 skipped |
| Live Ollama provider tests | 4/4 passed in 958.5 s |
| Official MCP interoperability | passed in the SDK venv |
| Full live evaluation | not a full pass, see section A |

Skipped tests are not counted as passes. Live provider tests were executed separately and passed.

### Remaining limitations

- qwen3 tool choice is still unreliable on `mixed_parallel_and_dependent`.
- A thinking-on live run can still hit the 900 second task timeout.
- Ollama context length on this machine is 4096.
- CPU percent was not measured in the runtime benchmark.
- MCP coverage is tools only.

## E. Documentation

README, `docs/OLLAMA.md` and `docs/AGENT_PLATFORM.md` were updated with the measured results and the Ollama idle-timeout behaviour.
