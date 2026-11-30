import json
import threading
import unittest

from brain.ollama_client import OllamaClient


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, lines=None, text=""):
        self.status_code = status_code
        self._json_data = json_data or {}
        self._lines = lines or []
        self.text = text

    def json(self):
        return self._json_data

    def iter_lines(self):
        for line in self._lines:
            yield line

    def read(self):
        return self.text.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeHttpClient:
    def __init__(self, tags_responses, stream_handler):
        self._tags_responses = list(tags_responses)
        self._stream_handler = stream_handler
        self.stream_payloads = []

    def get(self, url, timeout=None):
        if url.endswith("/api/tags"):
            nxt = self._tags_responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        if url.endswith("/api/ps"):
            return _FakeResponse(200, {"models": []})
        return _FakeResponse(404)

    def stream(self, method, url, json=None):
        self.stream_payloads.append(json)
        return self._stream_handler(json)

    def post(self, url, json=None, timeout=None):
        return _FakeResponse(200, {})

    def close(self):
        pass


class TestOllamaClient(unittest.TestCase):
    def test_availability_recovers_after_ttl_expiry(self):
        client = OllamaClient(model="qwen3:1.7b")
        fake = _FakeHttpClient(
            tags_responses=[
                ConnectionError("Ollama down"),
                _FakeResponse(200, {"models": [{"name": "qwen3:1.7b"}]}),
            ],
            stream_handler=lambda _: _FakeResponse(200),
        )
        client._client = fake

        self.assertFalse(client.is_available())
        # Force TTL expiration to simulate 5s passing
        client._avail_checked_at -= 10.0
        self.assertTrue(client.is_available())

    def test_multi_round_tool_calls_and_think_fallback(self):
        recorded_calls = []

        def executor(name, args):
            recorded_calls.append((name, args))
            return f"result_for_{name}"

        round_num = {"i": 0}

        def stream_handler(payload):
            # First call includes think=True; return 400 once to verify fallback
            if round_num["i"] == 0 and "think" in payload:
                round_num["i"] += 1
                return _FakeResponse(400, text="unknown field: think")

            if round_num["i"] == 1:
                round_num["i"] += 1
                return _FakeResponse(
                    200,
                    lines=[
                        json.dumps(
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": "tool_a",
                                                "arguments": {"x": 1},
                                            }
                                        }
                                    ],
                                },
                                "done": True,
                            }
                        )
                    ],
                )
            if round_num["i"] == 2:
                round_num["i"] += 1
                # Tools must STILL be offered in round 1 so multi-step chaining works!
                self.assertIn("tools", payload)
                return _FakeResponse(
                    200,
                    lines=[
                        json.dumps(
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "function": {
                                                "name": "tool_b",
                                                "arguments": {"y": 2},
                                            }
                                        }
                                    ],
                                },
                                "done": True,
                            }
                        )
                    ],
                )

            return _FakeResponse(
                200,
                lines=[
                    json.dumps({"message": {"content": "Final "}, "done": False}),
                    json.dumps({"message": {"content": "answer."}, "done": True}),
                ],
            )

        client = OllamaClient(model="qwen3:1.7b", tool_executor=executor)
        client._client = _FakeHttpClient(
            tags_responses=[_FakeResponse(200, {"models": [{"name": "qwen3:1.7b"}]})],
            stream_handler=stream_handler,
        )

        tools = [{"type": "function", "function": {"name": "tool_a"}}]
        output = "".join(
            client.chat_stream(
                [{"role": "user", "content": "test"}],
                tools=tools,
                think=True,
            )
        )
        self.assertEqual(output, "Final answer.")
        self.assertEqual(recorded_calls, [("tool_a", {"x": 1}), ("tool_b", {"y": 2})])

    def test_cancel_event_aborts_stream_early(self):
        cancel = threading.Event()

        def stream_handler(payload):
            lines = [
                json.dumps({"message": {"content": "one "}, "done": False}),
                json.dumps({"message": {"content": "two "}, "done": False}),
                json.dumps({"message": {"content": "three"}, "done": True}),
            ]
            return _FakeResponse(200, lines=lines)

        client = OllamaClient(model="qwen3:1.7b")
        client._client = _FakeHttpClient(
            tags_responses=[_FakeResponse(200, {"models": [{"name": "qwen3:1.7b"}]})],
            stream_handler=stream_handler,
        )

        collected = []
        for tok in client.chat_stream(
            [{"role": "user", "content": "count"}], cancel_event=cancel
        ):
            collected.append(tok)
            cancel.set()

        self.assertEqual(collected, ["one "])


if __name__ == "__main__":
    unittest.main()
