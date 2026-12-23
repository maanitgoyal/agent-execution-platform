# Agent evaluation (live)

- Recorded at: 2026-12-23T09:40:29Z
- Model: qwen3:8b
- Provider: ollama
- Configuration: {"agent_timeout_seconds": 900.0, "model": "qwen3:8b", "provider": "ollama", "reasoning_effort": "", "repeat": 1, "timeout_seconds": 180.0}

| Scenario | Repeat | Result | Status | Calls | Tokens | ms | Failed checks | Errors |
|---|---|---|---|---|---|---|---|---|
| single_tool | 1 | pass | completed | 1 | 3803 | 216434.33 | - | - |
| multiple_independent | 1 | pass | completed | 2 | 3840 | 142690.58 | - | - |
| dependent | 1 | pass | completed | 3 | 6079 | 239145.24 | - | - |
| tool_failure | 1 | pass | completed | 1 | 4930 | 420267.56 | - | - |
| tool_timeout | 1 | FAIL | completed | 1 | 4892 | 404109.93 | failure_observed | - |
| agent_cancellation | 1 | pass | cancelled | 1 | 1810 | 44162.78 | - | the task was cancelled |
| simultaneous_tasks | 1 | pass | completed | 4 | 14774 | 333570.93 | - | - |
| no_tool_required | 1 | pass | completed | 0 | 1714 | 18478.7 | - | - |
| mixed_parallel_and_dependent | 1 | FAIL | completed | 2 | 3918 | 116116.28 | tool_selection, dependency_order | - |
| read_only_none_needed | 1 | pass | completed | 1 | 3776 | 95882.16 | - | - |
| two_independent_reads | 1 | FAIL | timed_out | 2 | 1901 | 900006.16 | status | the task ran out of time |
| tool_failure_then_recovery | 1 | pass | completed | 2 | 4054 | 226191.8 | - | - |

## Aggregate

```json
{
  "scenarios": 12,
  "passed": 9,
  "completion_rate": 0.75,
  "task_success_rate": 0.75,
  "checks_passed": "80/84",
  "tool_selection_accuracy": 0.917,
  "argument_correctness": 1.0,
  "unnecessary_calls": 0,
  "dependency_execution_accuracy": 0.5,
  "policy_violation_count": 0,
  "average_iterations": 2.417,
  "average_tool_calls": 1.667,
  "input_tokens": 46959,
  "output_tokens": 8532,
  "total_tokens": 55491,
  "p50_latency_ms": 226191.8,
  "p95_latency_ms": 420267.56,
  "failure_rate": 0.0,
  "timeout_rate": 0.083,
  "total_duration_ms": 3157056.45,
  "repeats": 1
}
```
