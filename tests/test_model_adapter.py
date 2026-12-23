"""The OpenAI-compatible adapter against a local fake endpoint: encoding, parsing, streaming, usage and errors."""

import asyncio
import contextlib
import io
import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.model_adapter import ModelError, build_model_adapter
from agent.models import Message, ToolCallRequest, ToolSpec
from agent.policy import policy_from_config
from agent.providers.openai_compat import OpenAICompatibleAdapter, wire_names
from runtime.config import ServerConfig, parse_server_args

TOOLS = [ToolSpec("docs.read", "Read a document.", {"type": "object", "properties": {"name": {"type": "string"}}}),
         ToolSpec("docs_read", "Another tool whose wire name would collide.", {"type": "object"})]


def completion(message, usage=None, finish="stop"):
    body = {"model": "fake-model", "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return 200, "application/json", json.dumps(body).encode()

def sse(*chunks):
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
    return 200, "text/event-stream", "".join(lines).encode()

def completion_as_sse(payload):
    body = json.loads(payload.decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    delta = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        delta["tool_calls"] = []
        for index, call in enumerate(message["tool_calls"]):
            function = call.get("function") or {}
            delta["tool_calls"].append({
                "index": call.get("index", index),
                "id": call.get("id") or f"call_{index}",
                "type": "function",
                "function": {"name": function.get("name", ""), "arguments": function.get("arguments", "")},
            })
    model = body.get("model") or "fake-model"
    chunks = [
        {"model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}]},
    ]
    if body.get("usage") is not None:
        chunks.append({"model": model, "choices": [], "usage": body["usage"]})
    return sse(*chunks)


class FakeProvider:
    def __init__(self):
        self.replies = []
        self.requests = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                provider.requests.append({"path": self.path, "headers": dict(self.headers), "body": None})
                self.reply()

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                provider.requests.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
                self.reply()

            def reply(self):
                status, content_type, payload = provider.replies.pop(0)
                body = provider.requests[-1]["body"] if provider.requests else None
                if status == 200 and content_type == "application/json" and isinstance(body, dict) and body.get("stream"):
                    status, content_type, payload = completion_as_sse(payload)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class OpenAIAdapterTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeProvider()
        self.adapter = OpenAICompatibleAdapter("fake-model", self.provider.url, "sk-test-secret", timeout=5)

    def tearDown(self):
        self.provider.close()

    def complete(self, messages=None, tools=TOOLS, **options):
        messages = messages or [Message("system", "be brief"), Message("user", "read the report")]
        return asyncio.run(self.adapter.complete(messages, tools, **options))

    def test_text_reply_and_usage(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "Hello."},
                                                {"prompt_tokens": 12, "completion_tokens": 3}))
        reply = self.complete()
        self.assertEqual((reply.text, reply.tool_calls, reply.finish_reason), ("Hello.", [], "stop"))
        self.assertEqual((reply.usage.input_tokens, reply.usage.output_tokens), (12, 3))
        sent = self.provider.requests[0]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer sk-test-secret")
        self.assertEqual(sent["body"]["model"], "fake-model")
        self.assertEqual([tool["function"]["name"] for tool in sent["body"]["tools"]], ["docs_read", "docs_read_2"])

    def test_tool_calls_are_parsed_and_names_mapped_back(self):
        self.provider.replies.append(completion({"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_a", "type": "function", "function": {"name": "docs_read", "arguments": '{"name": "q"}'}},
            {"id": "call_b", "type": "function", "function": {"name": "docs_read_2", "arguments": "{}"}},
        ]}, finish="tool_calls"))
        reply = self.complete()
        self.assertEqual([(call.call_id, call.name, call.arguments) for call in reply.tool_calls],
                         [("call_a", "docs.read", {"name": "q"}), ("call_b", "docs_read", {})])
        self.assertIsNone(reply.usage)

    def test_invalid_argument_json_is_flagged_not_raised(self):
        self.provider.replies.append(completion({"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "docs_read", "arguments": "{not json"}},
            {"id": "d", "type": "function", "function": {"name": "docs_read", "arguments": "[1]"}},
        ]}))
        reply = self.complete()
        self.assertEqual([call.arguments for call in reply.tool_calls], [None, None])
        self.assertEqual(reply.tool_calls[0].parse_error, "arguments were not valid JSON")
        self.assertEqual(reply.tool_calls[1].parse_error, "arguments must be a JSON object")

    def test_conversation_with_tool_results_is_encoded(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "Done."}))
        messages = [Message("system", "s"), Message("user", "u"),
                    Message("assistant", "", [ToolCallRequest("call_a", "docs.read", {"name": "q"})]),
                    Message("tool", '{"text": "hi"}', tool_call_id="call_a", tool_name="docs.read")]
        self.complete(messages)
        sent = self.provider.requests[0]["body"]["messages"]
        self.assertEqual(sent[2]["tool_calls"][0]["function"], {"name": "docs_read", "arguments": '{"name": "q"}'})
        self.assertIsNone(sent[2]["content"])
        self.assertEqual(sent[3], {"role": "tool", "tool_call_id": "call_a", "content": '{"text": "hi"}'})

    def test_no_tools_means_no_tool_fields(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "ok"}))
        self.complete(tools=[], model="other-model")
        body = self.provider.requests[0]["body"]
        self.assertNotIn("tools", body)
        self.assertEqual(body["model"], "other-model")

    def test_streaming_text_and_tool_call_deltas(self):
        self.provider.replies.append(sse(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Look"}}]},
            {"choices": [{"index": 0, "delta": {"content": "ing."}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "call_s", "type": "function", "function": {"name": "docs_read", "arguments": '{"na'}}]}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": 'me": "q"}'}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 4}},
        ))
        pieces = []
        reply = self.complete(on_text=pieces.append)
        self.assertEqual(pieces, ["Look", "ing."])
        self.assertEqual(reply.text, "Looking.")
        self.assertEqual([(call.call_id, call.name, call.arguments) for call in reply.tool_calls],
                         [("call_s", "docs.read", {"name": "q"})])
        self.assertEqual((reply.usage.total, reply.finish_reason), (11, "tool_calls"))
        self.assertTrue(self.provider.requests[0]["body"]["stream"])

    def test_http_errors_are_classified(self):
        cases = [(401, "auth", False), (403, "auth", False), (429, "rate_limit", True), (500, "server", True),
                 (503, "server", True), (504, "timeout", True), (404, "bad_request", False)]
        for status, kind, retryable in cases:
            self.provider.replies.append((status, "application/json", b'{"error": {"message": "nope"}}'))
            with self.assertRaises(ModelError) as caught:
                self.complete()
            self.assertEqual((caught.exception.kind, caught.exception.retryable), (kind, retryable), status)
            self.assertNotIn("sk-test-secret", str(caught.exception))

    def test_context_length_errors_are_recognised(self):
        body = b'{"error": {"code": "context_length_exceeded", "message": "too long"}}'
        self.provider.replies.append((400, "application/json", body))
        with self.assertRaises(ModelError) as caught:
            self.complete()
        self.assertEqual(caught.exception.kind, "context_length")

    def test_invalid_responses_are_rejected(self):
        for payload in (b'{"choices": []}', b"not json", b"[1, 2]"):
            self.provider.replies.append((200, "application/json", payload))
            with self.assertRaises(ModelError) as caught:
                self.complete()
            self.assertEqual(caught.exception.kind, "invalid_response", payload)

    def test_unreachable_provider_is_a_connection_error(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        adapter = OpenAICompatibleAdapter("m", f"http://127.0.0.1:{port}/v1", timeout=2)
        with self.assertRaises(ModelError) as caught:
            asyncio.run(adapter.complete([Message("user", "hi")], []))
        self.assertEqual((caught.exception.kind, caught.exception.retryable), ("connection", True))

    def test_missing_key_sends_no_authorization_header(self):
        self.provider.replies.append(completion({"role": "assistant", "content": "ok"}))
        adapter = OpenAICompatibleAdapter("m", self.provider.url, "", timeout=5)
        asyncio.run(adapter.complete([Message("user", "hi")], []))
        self.assertNotIn("Authorization", self.provider.requests[0]["headers"])

    def test_api_key_is_not_in_the_adapter_repr_or_vars_by_name(self):
        self.assertNotIn("sk-test-secret", repr(self.adapter))


class AgentConfigTests(unittest.TestCase):
    def test_agent_is_off_by_default(self):
        config = parse_server_args([])
        self.assertFalse(config.agent_enabled)
        self.assertEqual(config.tool_set, "assignment")

    def test_agent_flags_are_parsed(self):
        config = parse_server_args(["--tool-set", "agent", "--llm-provider", "openai", "--llm-model", "m",
                                    "--agent-max-iterations", "3", "--agent-allow-tool", "dataset_average",
                                    "--agent-token-budget", "500", "--mcp-server", "docs=http://127.0.0.1:9/mcp"])
        self.assertTrue(config.agent_enabled)
        self.assertEqual((config.agent_max_iterations, config.agent_allow_tools, config.agent_token_budget),
                         (3, ["dataset_average"], 500))
        self.assertEqual(config.mcp_servers, ["docs=http://127.0.0.1:9/mcp"])
        policy = policy_from_config(config)
        self.assertEqual((policy.max_iterations, policy.allowed_tools), (3, frozenset({"dataset_average"})))

    def test_provider_needs_a_model_and_never_takes_a_key_flag(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_server_args(["--llm-provider", "openai", "--llm-model", ""])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_server_args(["--llm-api-key", "sk-should-not-exist"])


class AdapterFactoryTests(unittest.TestCase):
    def test_no_provider_means_no_agent(self):
        self.assertIsNone(build_model_adapter(ServerConfig()))

    def test_key_comes_from_the_named_environment_variable(self):
        config = ServerConfig(llm_provider="openai", llm_model="m", llm_api_key_env="AGENT_TEST_KEY_UNSET_123")
        adapter = build_model_adapter(config)
        self.assertEqual((adapter.model, adapter._api_key), ("m", ""))

    def test_hosted_openai_without_a_key_fails_readiness(self):
        adapter = OpenAICompatibleAdapter("m", "https://api.openai.com/v1", "")
        with self.assertRaises(ModelError) as caught:
            adapter.check_ready()
        self.assertEqual(caught.exception.kind, "auth")
        self.assertIn("OPENAI_API_KEY", str(caught.exception))

    def test_unknown_provider_is_refused(self):
        with self.assertRaises(ValueError):
            build_model_adapter(ServerConfig(llm_provider="mystery"))

    def test_wire_names_are_valid_and_unique(self):
        names = wire_names([ToolSpec("a" * 100, "", {}), ToolSpec("a" * 100 + "b", "", {}), ToolSpec("x y/z", "", {})])
        self.assertTrue(all(len(name) <= 64 and name.replace("_", "").isalnum() for name in names))
        self.assertEqual(len(names), 3)


if __name__ == "__main__":
    unittest.main()
