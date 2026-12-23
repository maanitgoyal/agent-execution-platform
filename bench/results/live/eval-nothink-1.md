# Agent evaluation (live)

- Recorded at: 2026-12-23T09:47:38Z
- Model: qwen3:8b
- Provider: ollama
- Configuration: {"agent_timeout_seconds": 900.0, "model": "qwen3:8b", "provider": "ollama", "reasoning_effort": "none", "repeat": 1, "timeout_seconds": 180.0}

| Scenario | Repeat | Result | Status | Calls | Tokens | ms | Failed checks | Errors |
|---|---|---|---|---|---|---|---|---|
| single_tool | 1 | pass | completed | 1 | 3396 | 15528.59 | - | - |
| multiple_independent | 1 | pass | completed | 2 | 3472 | 24174.21 | - | - |
| dependent | 1 | pass | completed | 3 | 5398 | 39550.85 | - | - |
| tool_failure | 1 | pass | completed | 1 | 3395 | 17501.71 | - | - |
| tool_timeout | 1 | pass | completed | 1 | 3407 | 19767.4 | - | - |
| agent_cancellation | 1 | pass | cancelled | 1 | 1669 | 12251.5 | - | the task was cancelled |
| simultaneous_tasks | 1 | pass | completed | 4 | 13556 | 76357.6 | - | - |
| no_tool_required | 1 | pass | completed | 0 | 1646 | 6072.1 | - | - |
| mixed_parallel_and_dependent | 1 | FAIL | completed | 2 | 3496 | 32773.46 | tool_selection, dependency_order | - |
| read_only_none_needed | 1 | pass | completed | 1 | 3395 | 22826.86 | - | - |
| two_independent_reads | 1 | pass | completed | 2 | 3535 | 49726.77 | - | - |
| tool_failure_then_recovery | 1 | pass | completed | 2 | 3510 | 42595.02 | - | - |

## Aggregate

```json
{
  "scenarios": 12,
  "passed": 11,
  "completion_rate": 0.917,
  "task_success_rate": 0.917,
  "checks_passed": "82/84",
  "tool_selection_accuracy": 0.917,
  "argument_correctness": 1.0,
  "unnecessary_calls": 0,
  "dependency_execution_accuracy": 0.5,
  "policy_violation_count": 0,
  "average_iterations": 2.417,
  "average_tool_calls": 1.667,
  "input_tokens": 48909,
  "output_tokens": 966,
  "total_tokens": 49875,
  "p50_latency_ms": 24174.21,
  "p95_latency_ms": 49726.77,
  "failure_rate": 0.0,
  "timeout_rate": 0.0,
  "total_duration_ms": 359126.07,
  "repeats": 1
}
```
