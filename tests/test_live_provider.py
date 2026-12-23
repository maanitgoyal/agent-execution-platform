"""Optional integration test against a real model.

Hosted (default): skipped unless an API key is in OPENAI_API_KEY (or the variable named by LLM_API_KEY_ENV)
and a model name is in LLM_MODEL. LLM_BASE_URL selects another compatible endpoint.
Local: set LLM_PROVIDER=ollama and LLM_MODEL (for example qwen3:8b). No key is used. Skipped when Ollama
is not running or does not have the model. The endpoint is always http://localhost:11434/v1, so a leftover
LLM_BASE_URL from a hosted provider is ignored.
Results depend on the model, so this checks that the platform works end to end, not that the model always chooses well.
"""

import asyncio
import os
import unittest

from agent.execution_manager import LocalRuntimeBackend
from agent.model_adapter import ModelError, build_model_adapter
from agent.models import AgentRequest
from agent.policy import AgentPolicy
from agent.service import AgentService
from runtime.config import PROVIDER_TIMEOUTS, ServerConfig
from tests.helpers import make_config, make_runtime

PROVIDER = os.environ.get("LLM_PROVIDER", "openai")
KEY_ENV = os.environ.get("LLM_API_KEY_ENV", "OPENAI_API_KEY")
MODEL = os.environ.get("LLM_MODEL", "")
CONFIGURED = bool(MODEL) and (PROVIDER == "ollama" or (PROVIDER == "openai" and os.environ.get(KEY_ENV)))


def live_config() -> ServerConfig:
    return ServerConfig(
        llm_provider=PROVIDER,
        llm_model=MODEL,
        llm_base_url="" if PROVIDER == "ollama" else os.environ.get("LLM_BASE_URL", ""),
        llm_api_key_env=KEY_ENV,
        llm_timeout=PROVIDER_TIMEOUTS.get(PROVIDER, 60.0),
        llm_reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", ""),
    )


@unittest.skipUnless(CONFIGURED, "set LLM_MODEL plus OPENAI_API_KEY, or LLM_PROVIDER=ollama, to run live tests")
class LiveProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            build_model_adapter(live_config()).check_ready()
        except ModelError as problem:
            raise unittest.SkipTest(f"live model not available: {problem}")

    def setUp(self):
        self.runtime = make_runtime(make_config(tool_set="agent"))
        self.adapter = build_model_adapter(live_config())
        self.service = AgentService(self.adapter, [LocalRuntimeBackend(self.runtime)],
                                    AgentPolicy(max_iterations=5, timeout=600, model_timeout=self.adapter.timeout))

    def tearDown(self):
        self.runtime.shutdown(0.5)

    def run_task(self, task, **options):
        return asyncio.run(self.service.run(AgentRequest(task), **options))

    def test_agent_completes_a_tool_task(self):
        result = self.run_task("Use the dataset_maximum tool to find the largest of 12, 47 and 30, then state it.")
        self.assertEqual(result.status, "completed", result.error)
        self.assertGreater(result.usage.total, 0)
        self.assertIn("47", result.final_response)
        self.assertTrue(any(call["status"] == "success" for call in result.tool_calls))

    def test_agent_uses_several_tools_for_one_task(self):
        result = self.run_task("Use the dataset_average tool and the dataset_maximum tool on the numbers 3, 9 and 6, "
                               "then report both results.")
        self.assertEqual(result.status, "completed", result.error)
        succeeded = {call["tool"] for call in result.tool_calls if call["status"] == "success"}
        self.assertEqual(succeeded, {"dataset_average", "dataset_maximum"})
        self.assertIn("9", result.final_response)
        self.assertIn("6", result.final_response)

    def test_agent_feeds_one_result_into_the_next_step(self):
        result = self.run_task("Read the document named incident-notes with read_document, then run analyse_text "
                               "on its text and tell me how many sentences it has.")
        self.assertEqual(result.status, "completed", result.error)
        succeeded = [call["tool"] for call in result.tool_calls if call["status"] == "success"]
        self.assertIn("read_document", succeeded)
        self.assertIn("analyse_text", succeeded)
        self.assertLess(succeeded.index("read_document"), succeeded.index("analyse_text"))
        self.assertTrue("4" in result.final_response or "four" in result.final_response.lower(), result.final_response)

    def test_streaming_text_arrives_in_pieces(self):
        pieces = []

        def on_event(kind, data):
            if kind == "text_delta":
                pieces.append(data["text"])

        result = self.run_task("Say hello in five words without using tools.", on_event=on_event, stream_text=True)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual("".join(pieces), result.final_response)


if __name__ == "__main__":
    unittest.main()
