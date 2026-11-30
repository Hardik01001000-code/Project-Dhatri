import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from brain import persona
from brain.memory import MemoryManager, _has_local_chroma_onnx_cache


class TestMemoryAndPersona(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="dhatri_brain_test_")
        self.profile_path = os.path.join(self.tmp_dir, "profile.json")
        self.learnings_path = os.path.join(self.tmp_dir, "learnings.json")
        self.chroma_dir = os.path.join(self.tmp_dir, "chroma")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_static_system_prompt_is_kv_cache_stable(self):
        with patch.object(persona, "_PROFILE_PATH", self.profile_path), patch.object(
            persona, "_LEARNINGS_PATH", self.learnings_path
        ):
            persona.set_user_name("Hardik")
            persona.record_learning("Keep spoken answers concise.")
            p1 = persona.build_static_system_prompt()
            p2 = persona.build_static_system_prompt()
            self.assertEqual(p1, p2)
            self.assertIn("Hardik", p1)
            self.assertIn("Keep spoken answers concise.", p1)
            self.assertNotIn("Current date and time:", p1)

            ctx = persona.build_turn_context(
                visual_context="[VISUAL CONTEXT — Hardik]",
                directive="[VISUAL QUERY]",
            )
            self.assertIn("[CURRENT TIME:", ctx)
            self.assertIn("[VISUAL CONTEXT — Hardik]", ctx)

    def test_record_learning_deduplicates_and_caps_rules(self):
        with patch.object(persona, "_LEARNINGS_PATH", self.learnings_path):
            self.assertTrue(persona.record_learning("Use Python examples"))
            self.assertFalse(persona.record_learning("use python examples"))
            for idx in range(25):
                persona.record_learning(f"Custom rule number {idx}")
            rules = persona.get_learnings()
            self.assertEqual(len(rules), persona._MAX_LEARNING_RULES)

    def test_memory_manager_filters_errors_and_strips_think(self):
        mem = MemoryManager(max_turns=2, chroma_dir=self.chroma_dir, enabled=False)
        mem.add_user_message("Hello")
        mem.add_assistant_message("<think>plan</think>Hi there!")
        self.assertEqual(
            mem.get_conversation_window(),
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ],
        )

        # Window trims to max_turns * 2 = 4 messages
        mem.add_user_message("Q2")
        mem.add_assistant_message("A2")
        mem.add_user_message("Q3")
        mem.pop_last_user_if_unanswered()
        self.assertEqual(len(mem.get_conversation_window()), 3)
        self.assertEqual(mem.get_conversation_window()[-1]["content"], "A2")
        mem.shutdown()

    def test_chromadb_persistence_and_dedup_when_onnx_cached(self):
        if not _has_local_chroma_onnx_cache():
            self.skipTest("Local Chroma ONNX embedding cache not present.")

        mem = MemoryManager(max_turns=5, chroma_dir=self.chroma_dir, enabled=True, offline_mode=True)
        try:
            self.assertFalse(
                mem.save_interaction(
                    "Hi",
                    "I'm sorry, I can't process your request right now. The Ollama LLM service is not running.",
                )
            )
            self.assertTrue(
                mem.save_interaction(
                    "What programming language do I use for Project Dhatri?",
                    "You build Project Dhatri in Python using PyQt6 and PyTorch.",
                )
            )
            # Duplicate ignored
            self.assertFalse(
                mem.save_interaction(
                    "What programming language do I use for Project Dhatri?",
                    "You build Project Dhatri in Python using PyQt6 and PyTorch.",
                )
            )
            # Trivial greeting skips retrieval
            self.assertEqual(mem.retrieve_relevant_memories("hello"), [])

            # Retrieval finds relevant memory when not in active window
            hits = mem.retrieve_relevant_memories("Which language is Project Dhatri built with?")
            self.assertTrue(len(hits) >= 1)
            self.assertIn("Python", hits[0])
        finally:
            mem.shutdown()


if __name__ == "__main__":
    unittest.main()
