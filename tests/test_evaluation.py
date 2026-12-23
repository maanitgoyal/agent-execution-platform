"""The evaluation framework scores scenarios correctly, including when the model gets them wrong."""

import unittest

from agent.evaluation import SCENARIOS, Scenario, run_all
from agent.model_adapter import ScriptedModel, text_reply, tool_reply


def scripted(scenario):
    return ScriptedModel(scenario.script() * scenario.copies)


class EvaluationTests(unittest.TestCase):
    def test_deterministic_scenarios_all_pass(self):
        report = run_all(scripted, live=False)
        self.assertEqual(report["summary"]["scenarios"], 38)
        self.assertIn("tool_selection_accuracy", report["summary"])
        self.assertIn("p95_latency_ms", report["summary"])
        failed = [row["scenario"] for row in report["scenarios"] if not row["passed"]]
        self.assertEqual(failed, [])
        self.assertEqual(report["summary"]["unnecessary_calls"], 0)

    def test_wrong_tool_choice_and_extra_calls_are_caught(self):
        def wrong(scenario):
            return ScriptedModel([
                tool_reply(("c1", "dataset_maximum", {"values": [4, 8, 15]}),
                           ("c2", "dataset_maximum", {"values": [4, 8, 15]})),
                text_reply("guess"),
            ])

        row = run_all(wrong, live=False, names=["single_tool"])["scenarios"][0]
        self.assertFalse(row["passed"])
        self.assertFalse(row["checks"]["tool_selection"])
        self.assertEqual(row["unnecessary_calls"], 1)

    def test_sequential_calls_fail_the_parallel_check(self):
        def sequential(scenario):
            return ScriptedModel([
                tool_reply(("c1", "dataset_average", {"values": [3, 9, 6]})),
                tool_reply(("c2", "dataset_maximum", {"values": [3, 9, 6]})),
                text_reply("done"),
            ])

        row = run_all(sequential, live=False, names=["multiple_independent"])["scenarios"][0]
        self.assertTrue(row["checks"]["tool_selection"])
        self.assertFalse(row["checks"]["parallel"])

    def test_live_mode_skips_scenarios_that_need_a_script(self):
        live = [scenario.name for scenario in SCENARIOS if scenario.live]
        self.assertNotIn("invalid_arguments", live)
        self.assertIn("dependent", live)
        self.assertTrue(all(isinstance(scenario, Scenario) for scenario in SCENARIOS))
        self.assertNotIn("write_requires_approval", live)
        self.assertNotIn("expired_approval", live)


if __name__ == "__main__":
    unittest.main()
