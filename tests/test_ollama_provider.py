"""Ollama as the model provider, against mocked HTTP responses shaped like real Ollama 0.40 replies."""

import asyncio
import contextlib
import io
import json
import os
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from agent import evaluation
from agent.execution_manager import LocalRuntimeBackend
from agent.model_adapter import ModelError, build_model_adapter
from agent.models import AgentRequest, Message, ToolSpec
from agent.policy import AgentPolicy
from agent.providers.ollama import OllamaAdapter, has_model
from agent.service import AgentService
from runtime.async_server import run_async_server
from runtime.bootstrap import check_agent_model
from runtime.config import ServerConfig, parse_server_args
from runtime.threaded_server import run_threaded_server
from tests.helpers import make_config, make_runtime
from tests.test_model_adapter import FakeProvider, completion, sse

NUMBERS = {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "number"}}},
           "required": ["values"]}
TOOLS = [ToolSpec("dataset_average", "Average of numbers.", NUMBERS),
         ToolSpec("dataset_maximum", "Largest of numbers.", NUMBERS)]
MISSING_MODEL = b'{"error":{"message":"model \'qwen3:8b\' not found","type":"not_found_error","param":null,"code":null}}'
HOSTED_ENV = {"OPENAI_API_KEY": "sk-should-never-be-sent", "LLM_BASE_URL": "https://api.openai.com/v1"}


def ollama_tool_calls(*calls, call_ids=None):
    return completion({
        "role": "assistant",
        "content": "",
        "reasoning": "The user wants numbers, so I will call the tools.",
        "tool_calls": [
            {"id": (call_ids or [f"call_{index}" for index in range(len(calls))])[index], "index": index,
             "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for index, (name, arguments) in enumerate(calls)
        ],
    }, {"prompt_tokens": 203, "prompt_tokens_details": {"cached_tokens": 1}, "completion_tokens": 54,
        "total_tokens": 257}, finish="tool_calls")

def ollama_text(text):
    return completion({"role": "assistant", "content": text, "reasoning": "Done thinking."},
                      {"prompt_tokens": 300, "completion_tokens": 12, "total_tokens": 312})

def model_list(*names):
    body = {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "library"} for name in names]}
    return 200, "application/json", json.dumps(body).encode()

def closed_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class OllamaConfigTests(unittest.TestCase):
    def test_ollama_defaults_to_the_local_server_and_ignores_hosted_settings(self):
        with mock.patch.dict(os.environ, HOSTED_ENV):
            config = parse_server_args(["--llm-provider", "ollama", "--llm-model", "qwen3:8b"])
            adapter = build_model_adapter(config)
        self.assertEqual((config.llm_base_url, config.llm_timeout, config.llm_reasoning_effort),
                         ("http://localhost:11434/v1", 180.0, ""))
        self.assertIsInstance(adapter, OllamaAdapter)
        self.assertEqual((adapter.model, adapter.base_url, adapter._api_key),
                         ("qwen3:8b", "http://localhost:11434/v1", ""))

    def test_base_url_timeout_and_reasoning_can_be_set(self):
        config = parse_server_args(["--llm-provider", "ollama", "--llm-model", "llama3.1:8b",
                                    "--llm-base-url", "http://gpu-box:11434/v1", "--llm-timeout", "30",
                                    "--llm-reasoning-effort", "none"])
        adapter = build_model_adapter(config)
        self.assertEqual((adapter.model, adapter.base_url, adapter.timeout, adapter.reasoning_effort),
                         ("llama3.1:8b", "http://gpu-box:11434/v1", 30.0, "none"))

    def test_a_config_built_in_code_never_falls_back_to_a_hosted_url(self):
        adapter = build_model_adapter(ServerConfig(llm_provider="ollama", llm_model="qwen3:8b"))
        self.assertEqual(adapter.base_url, "http://localhost:11434/v1")

    def test_hosted_provider_configuration_is_unchanged(self):
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": ""}):
            config = parse_server_args(["--llm-provider", "openai", "--llm-model", "gpt-4.1-mini"])
        self.assertEqual((config.llm_base_url, config.llm_timeout, config.llm_api_key_env),
                         ("https://api.openai.com/v1", 60.0, "OPENAI_API_KEY"))
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": "http://proxy.internal/v1", "OPENAI_API_KEY": "sk-x"}):
            config = parse_server_args(["--llm-provider", "openai", "--llm-model", "m"])
            adapter = build_model_adapter(config)
        self.assertEqual((adapter.base_url, adapter._api_key, adapter.provider), ("http://proxy.internal/v1", "sk-x", "openai"))

    def test_none_provider_still_needs_nothing(self):
        config = parse_server_args(["--llm-provider", "none"])
        self.assertFalse(config.agent_enabled)
        self.assertIsNone(build_model_adapter(config))
        self.assertTrue(check_agent_model(config))

    def test_model_names_match_like_ollama(self):
        self.assertTrue(has_model("qwen3:8b", ["qwen3:8b"]))
        self.assertTrue(has_model("qwen3", ["qwen3:latest"]))
        self.assertFalse(has_model("qwen3", ["qwen3:8b"]))
        self.assertFalse(has_model("qwen3:14b", ["qwen3:8b"]))


class OllamaAdapterTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeProvider()
        self.adapter = OllamaAdapter("qwen3:8b", self.provider.url, timeout=5)

    def tearDown(self):
        self.provider.close()

    def complete(self, adapter=None, **options):
        messages = [Message("system", "be brief"), Message("user", "average and maximum of 3, 9, 6")]
        return asyncio.run((adapter or self.adapter).complete(messages, TOOLS, **options))

    def test_requests_use_the_local_url_and_selected_model_without_a_key(self):
        self.provider.replies += [ollama_text("hi"), ollama_text("hi")]
        with mock.patch.dict(os.environ, HOSTED_ENV):
            self.complete()
            self.complete(model="llama3.1:8b")
        first, second = self.provider.requests
        self.assertEqual(first["path"], "/v1/chat/completions")
        self.assertNotIn("Authorization", first["headers"])
        self.assertNotIn("reasoning_effort", first["body"])
        self.assertEqual([tool["function"]["name"] for tool in first["body"]["tools"]],
                         ["dataset_average", "dataset_maximum"])
        self.assertEqual((first["body"]["model"], second["body"]["model"]), ("qwen3:8b", "llama3.1:8b"))
        self.assertTrue(first["body"]["stream"])
        self.assertTrue(self.adapter.request_timeout_is_idle)

    def test_reasoning_effort_is_sent_when_configured(self):
        self.provider.replies.append(ollama_text("hi"))
        self.complete(OllamaAdapter("qwen3:8b", self.provider.url, timeout=5, reasoning_effort="none"))
        self.assertEqual(self.provider.requests[0]["body"]["reasoning_effort"], "none")

    def test_tool_calls_are_parsed_and_reasoning_is_not_treated_as_text(self):
        self.provider.replies.append(ollama_tool_calls(("dataset_average", {"values": [3, 9, 6]}),
                                                       ("dataset_maximum", {"values": [3, 9, 6]}),
                                                       call_ids=["call_b4u2ltse", "call_uhhtx97h"]))
        reply = self.complete()
        self.assertEqual([(call.call_id, call.name, call.arguments) for call in reply.tool_calls],
                         [("call_b4u2ltse", "dataset_average", {"values": [3, 9, 6]}),
                          ("call_uhhtx97h", "dataset_maximum", {"values": [3, 9, 6]})])
        self.assertEqual((reply.text, reply.finish_reason), ("", "tool_calls"))
        self.assertEqual((reply.usage.input_tokens, reply.usage.output_tokens), (203, 54))

    def test_streamed_tool_calls_are_parsed(self):
        def chunk(delta, finish=None):
            return {"model": "qwen3:8b", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        self.provider.replies.append(sse(
            chunk({"content": "", "tool_calls": [{"id": "call_67bf3ach", "index": 0, "type": "function", "function": {
                "name": "dataset_average", "arguments": '{"values":[3,9,6]}'}}]}),
            chunk({"content": "", "tool_calls": [{"id": "call_emvcndm6", "index": 1, "type": "function", "function": {
                "name": "dataset_maximum", "arguments": '{"values":[3,9,6]}'}}]}),
            chunk({}, "tool_calls"),
            {"model": "qwen3:8b", "choices": [], "usage": {"prompt_tokens": 203, "completion_tokens": 219},
             "timings": {"prompt_n": 203, "predicted_n": 219}},
        ))
        pieces = []
        reply = self.complete(on_text=pieces.append)
        self.assertEqual(pieces, [])
        self.assertEqual([(call.call_id, call.name) for call in reply.tool_calls],
                         [("call_67bf3ach", "dataset_average"), ("call_emvcndm6", "dataset_maximum")])
        self.assertEqual((reply.usage.total, reply.finish_reason, reply.model), (422, "tool_calls", "qwen3:8b"))

    def test_object_arguments_are_accepted(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_obj", "index": 0, "type": "function",
             "function": {"name": "dataset_maximum", "arguments": {"values": [3, 9, 6]}}}]}, finish="tool_calls"))
        call = self.complete().tool_calls[0]
        self.assertEqual((call.name, call.arguments, call.parse_error),
                         ("dataset_maximum", {"values": [3, 9, 6]}, None))

    def test_bad_argument_json_from_the_model_is_flagged(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_x", "index": 0, "type": "function",
             "function": {"name": "dataset_average", "arguments": "{values: [3"}}]}, finish="tool_calls"))
        call = self.complete().tool_calls[0]
        self.assertEqual((call.arguments, call.parse_error), (None, "arguments were not valid JSON"))

    def test_missing_model_is_reported_clearly(self):
        self.provider.replies.append((404, "application/json", MISSING_MODEL))
        with self.assertRaises(ModelError) as caught:
            self.complete()
        self.assertEqual((caught.exception.kind, caught.exception.retryable), ("model_not_found", False))
        self.assertIn("ollama pull qwen3:8b", str(caught.exception))

    def test_wrong_base_url_path_is_reported_clearly(self):
        self.provider.replies.append((404, "text/plain", b"404 page not found"))
        with self.assertRaises(ModelError) as caught:
            self.complete()
        self.assertEqual(caught.exception.kind, "bad_request")
        self.assertIn("should end in /v1", str(caught.exception))

    def test_other_errors_keep_their_classes(self):
        cases = [(500, "server", True), (503, "server", True), (429, "rate_limit", True), (400, "bad_request", False)]
        for status, kind, retryable in cases:
            self.provider.replies.append((status, "application/json", b'{"error": {"message": "nope"}}'))
            with self.assertRaises(ModelError) as caught:
                self.complete()
            self.assertEqual((caught.exception.kind, caught.exception.retryable), (kind, retryable), status)

    def test_readiness_check_lists_the_installed_models(self):
        self.provider.replies += [model_list("llama3.1:8b", "qwen3:8b"), model_list("llama3.1:8b")]
        self.adapter.check_ready()
        self.assertEqual((self.provider.requests[0]["path"], self.provider.requests[0]["body"]), ("/v1/models", None))
        with self.assertRaises(ModelError) as caught:
            self.adapter.check_ready()
        self.assertEqual(caught.exception.kind, "model_not_found")
        self.assertIn("ollama pull qwen3:8b", str(caught.exception))

    def test_missing_server_is_reported_clearly(self):
        adapter = OllamaAdapter("qwen3:8b", f"http://127.0.0.1:{closed_port()}/v1", timeout=2)
        for attempt in (adapter.check_ready, lambda: self.complete(adapter)):
            with self.assertRaises(ModelError) as caught:
                attempt()
            self.assertEqual((caught.exception.kind, caught.exception.retryable), ("connection", True))
            self.assertIn("ollama serve", str(caught.exception))

    def test_credentials_in_the_base_url_never_reach_error_messages(self):
        adapter = OllamaAdapter("qwen3:8b", f"http://user:secret@127.0.0.1:{closed_port()}/v1", timeout=2)
        with self.assertRaises(ModelError) as caught:
            adapter.check_ready()
        self.assertNotIn("secret", str(caught.exception))

    def test_a_server_that_never_answers_is_a_timeout(self):
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen(1)
            adapter = OllamaAdapter("qwen3:8b", f"http://127.0.0.1:{silent.getsockname()[1]}/v1", timeout=0.5)
            with self.assertRaises(ModelError) as caught:
                self.complete(adapter)
        self.assertEqual((caught.exception.kind, caught.exception.retryable), ("timeout", True))
        self.assertIn("--llm-timeout", str(caught.exception))

    def test_a_slow_stream_succeeds_while_chunks_keep_arriving(self):
        provider = SlowStreamProvider(gap=0.15, chunks=6)
        try:
            adapter = OllamaAdapter("qwen3:8b", provider.url, timeout=0.5)
            started = time.perf_counter()
            reply = self.complete(adapter)
        finally:
            provider.close()
        self.assertGreater(time.perf_counter() - started, 0.5)
        self.assertEqual(reply.text, "done")
        self.assertEqual(reply.finish_reason, "stop")
        self.assertEqual(reply.usage.output_tokens, 6)

    def test_a_stream_that_goes_quiet_is_an_idle_timeout(self):
        provider = SlowStreamProvider(gap=0.8, chunks=2)
        try:
            adapter = OllamaAdapter("qwen3:8b", provider.url, timeout=0.3)
            with self.assertRaises(ModelError) as caught:
                self.complete(adapter)
        finally:
            provider.close()
        self.assertEqual((caught.exception.kind, caught.exception.retryable), ("timeout", True))


class SlowStreamProvider:
    def __init__(self, gap, chunks):
        self.gap = gap
        self.chunks = chunks
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for index in range(provider.chunks):
                        time.sleep(provider.gap)
                        piece = "done" if index == provider.chunks - 1 else ""
                        finish = "stop" if index == provider.chunks - 1 else None
                        chunk = {"model": "qwen3:8b", "choices": [{"index": 0, "delta": {"content": piece},
                                                                  "finish_reason": finish}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    usage = {"model": "qwen3:8b", "choices": [],
                             "usage": {"prompt_tokens": 4, "completion_tokens": provider.chunks}}
                    self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    return

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class OllamaAgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeProvider()
        self.runtime = make_runtime(make_config(tool_set="agent"))
        self.service = AgentService(OllamaAdapter("qwen3:8b", self.provider.url, timeout=5),
                                    [LocalRuntimeBackend(self.runtime)], AgentPolicy(max_iterations=4, timeout=30))

    def tearDown(self):
        self.service.close()
        self.runtime.shutdown(0.5)
        self.provider.close()

    def run_task(self, task="Find the average and the maximum of 3, 9 and 6.", **options):
        return asyncio.run(self.service.run(AgentRequest(task, **options)))

    def test_tool_results_go_back_to_the_model_and_the_loop_finishes(self):
        self.provider.replies += [
            ollama_tool_calls(("dataset_average", {"values": [3, 9, 6]}), ("dataset_maximum", {"values": [3, 9, 6]})),
            ollama_text("The average is 6 and the maximum is 9."),
        ]
        result = self.run_task()
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.final_response, "The average is 6 and the maximum is 9.")
        self.assertEqual(sorted((call["tool"], call["status"]) for call in result.tool_calls),
                         [("dataset_average", "success"), ("dataset_maximum", "success")])
        self.assertEqual(result.usage.total, 257 + 312)
        second = self.provider.requests[1]["body"]["messages"]
        assistant = next(message for message in second if message.get("tool_calls"))
        self.assertEqual([call["function"]["name"] for call in assistant["tool_calls"]],
                         ["dataset_average", "dataset_maximum"])
        results = {message["tool_call_id"]: json.loads(message["content"]) for message in second
                   if message["role"] == "tool"}
        self.assertEqual(results, {"call_0": {"average": 6.0, "count": 3}, "call_1": {"maximum": 9, "count": 3}})

    def test_dependent_calls_over_several_turns(self):
        self.provider.replies += [
            ollama_tool_calls(("read_document", {"name": "incident-notes"})),
            ollama_tool_calls(("analyse_text", {"text": "The database became unreachable. Service was restored."})),
            ollama_text("The notes have two sentences."),
        ]
        result = self.run_task("Read the incident notes and analyse their text.")
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual([call["tool"] for call in result.tool_calls], ["read_document", "analyse_text"])
        self.assertEqual(len(self.provider.requests), 3)
        self.assertEqual(self.provider.requests[2]["body"]["messages"][-1]["role"], "tool")

    def test_iteration_budget_stops_a_model_that_keeps_calling_tools(self):
        self.provider.replies += [ollama_tool_calls(("dataset_maximum", {"values": [1, 2]})) for _ in range(3)]
        result = self.run_task(max_iterations=2)
        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(len(self.provider.requests), 2)

    def test_invalid_tool_choices_are_rejected_and_reported_back(self):
        self.provider.replies += [
            ollama_tool_calls(("delete_everything", {}), ("dataset_average", {"values": "3, 9, 6"})),
            ollama_text("I could not use those tools."),
        ]
        result = self.run_task()
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(sorted(call["status"] for call in result.tool_calls), ["invalid_arguments", "unknown_tool"])
        errors = [json.loads(message["content"])["status"] for message in self.provider.requests[1]["body"]["messages"]
                  if message["role"] == "tool"]
        self.assertEqual(sorted(errors), ["invalid_arguments", "unknown_tool"])

    def test_missing_model_fails_the_task_without_retrying(self):
        self.provider.replies.append((404, "application/json", MISSING_MODEL))
        result = self.run_task()
        self.assertEqual(result.status, "failed")
        self.assertIn("ollama pull qwen3:8b", result.error)
        self.assertEqual(len(self.provider.requests), 1)

    def test_a_temporary_server_error_is_retried(self):
        self.provider.replies += [(500, "application/json", b'{"error": {"message": "busy"}}'), ollama_text("ok")]
        result = self.run_task()
        self.assertEqual((result.status, result.final_response), ("completed", "ok"))
        self.assertEqual(len(self.provider.requests), 2)


class OllamaStartupTests(unittest.TestCase):
    def config(self):
        return ServerConfig(port=0, llm_provider="ollama", llm_model="qwen3:8b",
                            llm_base_url=f"http://127.0.0.1:{closed_port()}/v1", log_level="ERROR")

    def test_servers_refuse_to_start_when_ollama_is_not_running(self):
        for run in (run_threaded_server, run_async_server):
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertEqual(run(self.config()), 2)
            self.assertIn("could not reach Ollama", errors.getvalue())

    def test_live_evaluation_stops_when_the_model_is_missing(self):
        provider = FakeProvider()
        provider.replies.append(model_list("llama3.1:8b"))
        errors = io.StringIO()
        try:
            with contextlib.redirect_stderr(errors):
                code = evaluation.main(["--live", "--llm-provider", "ollama", "--llm-model", "qwen3:8b",
                                        "--llm-base-url", provider.url])
        finally:
            provider.close()
        self.assertEqual(code, 2)
        self.assertIn("ollama pull qwen3:8b", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
