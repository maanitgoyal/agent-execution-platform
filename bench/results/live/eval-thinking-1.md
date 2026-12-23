# Agent evaluation (live)

- Recorded at: 2026-12-23T08:39:03Z
- Model: qwen3:8b
- Provider: ollama
- Configuration: {"agent_timeout_seconds": 900.0, "model": "qwen3:8b", "provider": "ollama", "reasoning_effort": "", "repeat": 1, "timeout_seconds": 180.0}

| Scenario | Repeat | Result | Status | Calls | Tokens | ms | Failed checks | Errors |
|---|---|---|---|---|---|---|---|---|
| single_tool | 1 | pass | completed | 1 | 3759 | 146738.86 | - | - |
| multiple_independent | 1 | pass | completed | 2 | 3879 | 109606.08 | - | - |
| dependent | 1 | pass | completed | 3 | 6328 | 239773.76 | - | - |
| tool_failure | 1 | pass | completed | 1 | 4315 | 209227.15 | - | - |
| tool_timeout | 1 | pass | completed | 1 | 4024 | 154082.81 | - | - |
| agent_cancellation | 1 | pass | cancelled | 1 | 1851 | 49093.29 | - | the task was cancelled |
| simultaneous_tasks | 1 | pass | completed | 4 | 14584 | 278015.24 | - | - |
| no_tool_required | 1 | pass | completed | 0 | 1717 | 18704.43 | - | - |
| mixed_parallel_and_dependent | 1 | FAIL | completed | 2 | 5136 | 410493.92 | tool_selection, dependency_order | - |
| read_only_none_needed | 1 | pass | completed | 1 | 3761 | 89448.06 | - | - |
| two_independent_reads | 1 | pass | completed | 2 | 3954 | 117466.98 | - | - |
| tool_failure_then_recovery | 1 | pass | completed | 2 | 6235 | 234626.37 | - | - |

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
  "average_iterations": 2.5,
  "average_tool_calls": 1.667,
  "input_tokens": 50448,
  "output_tokens": 9095,
  "total_tokens": 59543,
  "p50_latency_ms": 154082.81,
  "p95_latency_ms": 278015.24,
  "failure_rate": 0.0,
  "timeout_rate": 0.0,
  "total_duration_ms": 2057276.95,
  "repeats": 1
}
```
