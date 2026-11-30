import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from brain.core import DhatriEngine, classify_query
from brain.memory import MemoryManager
from brain.tools import execute_tool, get_tool_definitions
from brain.tools import wikipedia_tool
from brain.vision_bridge import get_visual_context, get_visual_context_for_query
from vision_microservice import main_vision_service as vms


class TestCoreAndTools(unittest.TestCase):
    def test_query_classifier_handles_visual_and_lowercase_whisper(self):
        self.assertEqual(classify_query("who is sitting in front of you?"), "visual")
        self.assertEqual(classify_query("where is my phone"), "visual")
        self.assertEqual(classify_query("who is cillian murphy"), "factual")
        self.assertEqual(classify_query("tell me about quantum computing"), "factual")
        self.assertEqual(classify_query("explain how to debug this python bug"), "analytical")
        self.assertEqual(classify_query("write me a short haiku about stars"), "creative")
        self.assertEqual(classify_query("what time is it right now"), "conversational")

    def test_execute_tool_validates_signature_and_unknown_kwargs(self):
        # Extra unexpected argument is stripped safely without TypeError
        res = execute_tool("get_datetime_info", {"action": "now", "bogus_kwarg": 123})
        self.assertIn("Current date and time:", res)

        # Missing required argument returns structured hint
        err = execute_tool("get_datetime_info", {})
        self.assertIn("missing required argument", err)

    def test_offline_mode_filters_wikipedia_tool_and_blocks_requests(self):
        online_names = [t["function"]["name"] for t in get_tool_definitions(offline_mode=False)]
        offline_names = [t["function"]["name"] for t in get_tool_definitions(offline_mode=True)]
        self.assertIn("search_wikipedia", online_names)
        self.assertNotIn("search_wikipedia", offline_names)

        msg = wikipedia_tool.search_wikipedia("Marie Curie", offline=True)
        self.assertIn("Offline mode is enabled", msg)

    def test_vision_bridge_preserves_none_and_guides_visual_query_when_off(self):
        vms._reset_runtime_outputs(status="stopped")
        self.assertIsNone(get_visual_context())
        ctx = get_visual_context_for_query(is_visual=True, allow_http_fallback=False)
        self.assertIsNotNone(ctx)
        self.assertIn("Camera is currently OFF", ctx)

    def test_engine_end_to_end_stream_strips_think_and_records_clean_memory(self):
        tmp_dir = tempfile.mkdtemp(prefix="dhatri_engine_test_")
        try:
            mem = MemoryManager(max_turns=5, chroma_dir=tmp_dir, enabled=False)
            with patch("brain.core.OllamaClient.is_available", return_value=True), patch(
                "brain.core.OllamaClient.list_models", return_value=["qwen3:1.7b"]
            ), patch(
                "brain.core.OllamaClient.get_running_models", return_value=[]
            ):
                engine = DhatriEngine(model="qwen3:1.7b", memory=mem)

            def fake_stream(*args, **kwargs):
                yield "<thi"
                yield "nk>secret</think>\n"
                yield "Hello Hardik!"

            with patch.object(engine.ollama, "chat_stream", side_effect=fake_stream), patch.object(
                engine.ollama, "list_models", return_value=["qwen3:1.7b"]
            ), patch.object(engine.ollama, "get_running_models", return_value=[]):
                tokens = list(engine.process_prompt_stream("Hi Dhatri"))

            self.assertEqual("".join(tokens), "Hello Hardik!")
            self.assertEqual(engine.conversation_history[-1]["content"], "Hello Hardik!")

            # Cancellation pops unanswered user prompt
            cancel = threading.Event()
            cancel.set()
            cancelled_tokens = list(
                engine.process_prompt_stream("Cancelled prompt", cancel_event=cancel)
            )
            self.assertEqual(cancelled_tokens, [])
            self.assertEqual(len(engine.conversation_history), 2)
            engine.shutdown()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
