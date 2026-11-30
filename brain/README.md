# 🧠 Brain Microservice

The **Brain Microservice** is the central reasoning, memory, and tool-orchestration engine for Project Dhatri. It routes user input (text or transcribed speech), selects a hardware-safe local LLM profile via Ollama, streams responses sentence-by-sentence to the Speak microservice, and renders progressive output in the PyQt6 GUI.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Hardware-Adaptive Local LLM** | Dynamically selects `qwen3:1.7b`, `qwen2.5:3b`, or `qwen3:4b` via Ollama based on live VRAM & RAM headroom |
| **KV-Cache Stable Prompting** | Separates static persona/learnings from volatile per-turn time, vision, and memory blocks to preserve Ollama's KV-cache prefix |
| **3-Tier Memory** | Thread-safe sliding window (Tier 1) + async ChromaDB episodic recall (Tier 2) + persistent `profile.json` & `learnings.json` (Tier 3) |
| **Code-Safe Sentence Streaming** | Stateful `<think>` stripping + code-block-aware chunking so TTS speaks a concise notice instead of raw syntax |
| **Cooperative Cancellation** | Aborts active Ollama streams immediately on `Escape`, `Clear`, or wake-word barge-in |
| **Multi-Round Tools & Grounding** | Signature-validated tool execution: `search_wikipedia` (cached + offline toggle), `get_datetime_info`, `remember_user_fact`, `record_behavioral_rule`, `get_system_status` |
| **Vision Bridge (L1 + L2)** | Injects real-time YOLO/ArcFace context (plus explicit camera-OFF guidance) and supports optional on-demand Moondream snapshot VLM swapping |

---

## 🏗️ Architecture

```
brain/
├── __init__.py              # Package exports (process_prompt, process_prompt_stream, etc.)
├── __main__.py              # CLI entrypoint (`python -m brain`)
├── core.py                  # DhatriEngine — routing, orchestration, memory, streaming
├── resource_manager.py      # Live VRAM/RAM/CPU governor for 4 GB GPU + sibling coexistence
├── ollama_client.py         # Thread-safe streaming HTTP client with TTL health & cancellation
├── memory.py                # 3-tier memory (RAM sliding window + async ChromaDB)
├── persona.py               # Static system prompt, turn context builder, profile & learnings
├── vision_bridge.py         # Level-1 metadata + camera-OFF notice + Level-2 VLM swap
├── sentence_streamer.py     # ThinkTagFilter + code-safe SentenceStreamer
├── benchmark_resources.py   # Local hardware & TTFT/VRAM benchmark script
├── main.py                  # Standalone Brain + Speak interactive CLI
├── tools/
│   ├── __init__.py          # Signature-validated tool registry
│   ├── wikipedia_tool.py    # Pooled, cached Wikipedia REST API with offline mode guard
│   ├── datetime_tool.py     # Date & duration calculations
│   ├── memory_tool.py       # Explicit user-fact & behavioral-rule persistence
│   └── system_tool.py       # Local CPU/RAM/VRAM/Vision diagnostics tool
├── tests/                   # Offline unit & integration test suite (`unittest`)
└── README.md                # This file

# Auto-generated at runtime (git-ignored):
# ├── profile.json           # Persistent user profile (name, interests, preferences)
# ├── learnings.json         # Behavioral rules learned from feedback (capped)
# └── data/chroma/           # Persistent ChromaDB vector store
```

---

## 🚀 Prerequisites & Hardware Tuning

1. Install **Ollama** from `https://ollama.com` and pull a recommended model for 4 GB VRAM laptops:
   ```bash
   ollama pull qwen3:1.7b   # Fits comfortably alongside Vision + Speak (~1.4 GB VRAM)
   ollama pull qwen2.5:3b   # Balanced 3B option (~1.9-2.2 GB VRAM with q8_0 KV cache)
   # Optional for Vision OFF / Quality mode:
   ollama pull qwen3:4b
   ```
2. Recommended Ollama environment variables on 4 GB VRAM Windows hosts:
   - `OLLAMA_FLASH_ATTENTION=1`
   - `OLLAMA_KV_CACHE_TYPE=q8_0`

---

## ⚙️ Configuration (`config.json`)

`config_manager.py` auto-generates `config.json` (git-ignored) at the repository root on first launch. Brain settings live under `"brain"` and can be edited live via **Settings (`Ctrl + ,`) → 🧠 Brain**:

```json
{
    "brain": {
        "model": "auto",
        "preferred_model": "qwen2.5:3b",
        "fallback_model": "qwen3:1.7b",
        "ollama_url": "http://127.0.0.1:11434",
        "resource_profile": "auto",
        "num_ctx": 2048,
        "keep_alive": "2m",
        "thinking_mode": "auto",
        "max_conversation_turns": 10,
        "memory_enabled": true,
        "memory_top_k": 3,
        "offline_mode": false,
        "allow_vision_vlm": false,
        "vision_vlm_model": "moondream",
        "lazy_load_tts_when_muted": true
    }
}
```

---

## 🧪 Testing & Diagnostics

```bash
# Run Brain unit & integration tests (offline, deterministic)
python -m unittest discover -s brain/tests -v

# Check live hardware snapshot, Ollama residency, and latency
python brain/benchmark_resources.py

# Interactive CLI (Brain + Speak)
python -m brain
```
