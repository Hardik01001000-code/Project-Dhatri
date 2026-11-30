import unittest

from brain.resource_manager import (
    HardwareSnapshot,
    match_installed_model,
    select_runtime_plan,
)


class TestResourceManager(unittest.TestCase):
    def test_match_installed_model_prefers_exact_tag(self):
        installed = ["qwen3:1.7b", "qwen3:4b", "qwen2.5:3b"]
        self.assertEqual(match_installed_model("qwen3:4b", installed), "qwen3:4b")
        self.assertEqual(match_installed_model("qwen3:1.7b", installed), "qwen3:1.7b")
        self.assertEqual(match_installed_model("qwen2.5", installed), "qwen2.5:3b")

    def test_tight_vram_with_vision_selects_eco_and_caps_ctx(self):
        # Simulates real 4 GB RTX 3050 with 1.3 GB desktop + Speak + Vision leaving ~1.55 GB free
        snap = HardwareSnapshot(
            cpu_count=12,
            ram_total_mb=16100.0,
            ram_free_mb=2700.0,
            cuda_available=True,
            vram_total_mb=4096.0,
            vram_free_mb=1550.0,
            vision_active=True,
            tts_muted=False,
        )
        cfg = {
            "model": "auto",
            "preferred_model": "qwen2.5:3b",
            "fallback_model": "qwen3:1.7b",
            "resource_profile": "auto",
            "thinking_mode": "auto",
            "num_ctx": 2048,
            "keep_alive": "5m",
        }
        plan = select_runtime_plan(
            cfg,
            snap,
            installed_models=["qwen3:4b", "qwen2.5:3b", "qwen3:1.7b"],
            query_type="conversational",
        )
        self.assertEqual(plan.profile, "eco")
        self.assertEqual(plan.model, "qwen3:1.7b")
        self.assertEqual(plan.num_ctx, 2048)
        self.assertEqual(plan.keep_alive, "2m")
        self.assertIs(plan.think, False)

    def test_resident_ollama_vram_prevents_false_downgrade(self):
        # Suppose qwen2.5:3b is already holding 2100 MB VRAM, leaving 600 MB raw free
        snap = HardwareSnapshot(
            cpu_count=12,
            cuda_available=True,
            vram_total_mb=4096.0,
            vram_free_mb=600.0,
            vision_active=False,
        )
        ps = [{"name": "qwen2.5:3b", "size_vram": 2100 * 1024 * 1024}]
        cfg = {
            "model": "auto",
            "preferred_model": "qwen2.5:3b",
            "resource_profile": "auto",
            "thinking_mode": "auto",
            "num_ctx": 2048,
        }
        plan = select_runtime_plan(
            cfg,
            snap,
            installed_models=["qwen2.5:3b", "qwen3:1.7b"],
            ollama_ps_models=ps,
            query_type="analytical",
        )
        self.assertEqual(plan.profile, "balanced")
        self.assertEqual(plan.model, "qwen2.5:3b")
        self.assertEqual(plan.effective_free_vram_mb, 2700.0)

    def test_cpu_fallback_caps_threads_for_sibling_services(self):
        snap = HardwareSnapshot(cpu_count=12, cuda_available=False)
        plan = select_runtime_plan(
            {"model": "auto", "resource_profile": "auto"},
            snap,
            installed_models=["qwen3:1.7b"],
            query_type="analytical",
        )
        self.assertEqual(plan.profile, "cpu")
        self.assertEqual(plan.num_thread, 6)
        self.assertIs(plan.think, True)


if __name__ == "__main__":
    unittest.main()
