"""Hardware, VRAM, RAM, and LLM latency benchmark utility for Dhatri Brain.

Run: python brain/benchmark_resources.py
Measures host resources, Ollama model residency, time-to-first-token (TTFT),
and effective tokens/sec under the active hardware profile.
"""

from __future__ import annotations

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from brain.core import DhatriEngine  # noqa: E402
from brain.resource_manager import get_hardware_snapshot  # noqa: E402


def main() -> None:
    snap = get_hardware_snapshot()
    print("=== Dhatri Hardware Snapshot ===")
    print(f"CPU logical cores : {snap.cpu_count}")
    print(f"RAM               : {snap.ram_free_mb} MB free / {snap.ram_total_mb} MB total")
    print(
        f"GPU CUDA          : {snap.cuda_available} "
        f"({snap.vram_free_mb} MB free / {snap.vram_total_mb} MB total)"
    )
    print(f"Vision Active     : {snap.vision_active}")
    print(f"TTS Muted         : {snap.tts_muted}")

    engine = DhatriEngine()
    diag = engine.get_diagnostics()
    print("\n=== Brain Diagnostics ===")
    print(f"Ollama Available  : {diag['ollama_available']} ({diag['ollama_url']})")
    print(f"Installed Models  : {diag['installed_models']}")
    print(f"Active / Target   : {diag['model']} (profile={diag['resource_profile']})")
    print(
        f"Ollama Residency  : VRAM={diag['ollama_vram_mb']} MB | "
        f"CPU Spill={diag['ollama_ram_mb']} MB"
    )

    if diag["ollama_available"]:
        prompt = "Reply in one short sentence: what is the capital of Japan?"
        t0 = time.perf_counter()
        ttft = None
        tokens = 0
        out = []
        for tok in engine.process_prompt_stream(prompt):
            if ttft is None:
                ttft = time.perf_counter() - t0
            tokens += 1
            out.append(tok)
        total = time.perf_counter() - t0
        print("\n=== Inference Benchmark ===")
        print(f"Output            : {''.join(out).strip()}")
        print(f"TTFT              : {(ttft or 0.0) * 1000:.1f} ms")
        print(f"Total Time        : {total:.2f} s ({tokens} chunks)")
        post = engine.get_diagnostics()
        print(
            f"Post-Run Ollama   : VRAM={post['ollama_vram_mb']} MB | "
            f"CPU Spill={post['ollama_ram_mb']} MB"
        )
    else:
        print("\nOllama is not reachable; skipping live inference benchmark.")

    engine.shutdown()


if __name__ == "__main__":
    main()
