# 🤖 Project Dhatri

**Dhatri** is a multi-modal AI assistant that can see, hear, think, and speak — built as a modular microservices system with a modern PyQt6 desktop GUI. Core inference runs **100% locally** on your machine using local LLMs (Ollama), real-time open-vocabulary object detection & face recognition, on-device speech recognition, and zero-shot voice-cloned text-to-speech.

---

## ✨ Features

| Capability | Technology | What It Does |
|-----------|-----------|--------------|
| 👁️ **Vision** | YOLOE-26 / YOLO26 (FP16 CUDA) + SCRFD-10GF & ArcFace-R50 (ONNX CPU) | Real-time open-vocabulary & COCO object detection, IoU tracking, 5-pt aligned face recognition, and interactive Face Enrollment UI |
| 🎙️ **Listening** | OpenWakeWord + 80Hz DC-Blocker + WebRTC VAD + Faster-Whisper | Self-healing microphone capture, custom `"Dhatri"` wake word (plus built-in fallbacks), adaptive noise floor, and local STT |
| 🔊 **Speaking** | MeloTTS + OpenVoice V2 | Sentence-pipelined text-to-speech with zero-shot voice cloning, embedding caching, and markdown/code text normalization |
| 🧠 **Brain** | Ollama (`qwen3:1.7b` / `qwen2.5:3b` / `qwen3:4b`) + ChromaDB | Hardware-adaptive local LLM reasoning, 3-tier persistent memory, tool calling (Wikipedia, Datetime, Memory, System), and Vision L1/L2 bridge |
| 🖥️ **GUI** | PyQt6 | Cyber-glass dark interface with animated AI Orb, streaming markdown & code cards, live Vision HUD, Preferences, Diagnostics, and System Tray |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                main.py                                  │
│        (venv auto-relaunch, CUDA safety probe, PyTorch init, GUI)       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        PyQt6 GUI (MainWindow)                           │
│  ┌────────────────┐  ┌──────────────────┐  ┌─────────────────────────┐  │
│  │   ChatView     │  │   HeaderBar &    │  │  VisualizerOverlay &    │  │
│  │ (Markdown,     │  │   VisionPanel    │  │  Settings / Diagnostics │  │
│  │  Code Cards)   │  │  (HUD / Pop-out) │  │  / Face Enrollment      │  │
│  └────────────────┘  └──────────────────┘  └─────────────────────────┘  │
└──────┬─────────────────────┬─────────────────────┬──────────────────────┘
       │                     │                     │
       ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│ ListenThread │      │ BrainThread  │      │ SpeakThread  │      │ VideoThread  │
│  (QThread    │      │  (QThread +  │      │  (QThread +  │      │  (QThread)   │
│  Supervisor) │      │  Cancel)     │      │  Echo Mute)  │      │              │
└──────┬───────┘      └──────┬───────┘      └──────┬───────┘      └──────┬───────┘
       │                     │                     │                     │
       ▼                     ▼                     ▼                     ▼
┌──────────────┐      ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
│    Listen    │      │    Brain     │◄────►│    Speak     │      │    Vision    │
│  µService    │      │   µService   │      │  µService    │      │   µService   │
│              │      │              │      │              │      │              │
│ StreamMgr    │      │ Ollama LLM   │      │ TextNorm     │      │ CameraMgr    │
│ OpenWakeWord │      │ ResourceGov  │      │ MeloTTS      │      │ YOLOE/YOLO26 │
│ WebRTC VAD   │      │ 3-Tier Mem   │      │ OpenVoice V2 │      │ SCRFD+ArcFace│
│ FasterWhisper│      │ Tools/Vision │      │              │      │ FastAPI SSE  │
└──────────────┘      └──────────────┘      └──────────────┘      └──────────────┘
```

All microservices run inside the same Python runtime with thread-safe queues and cooperative cancellation — zero inter-process serialization overhead, while still offering standalone CLI / FastAPI entrypoints per service.

---

## 📦 Project Structure

```
Project-Dhatri/
├── main.py                              # Entry point — venv bootstrap, CUDA check, GUI launch
├── config_manager.py                    # Thread-safe singleton manager for runtime config.json
├── requirements.txt                     # Root Python dependencies
├── README.md                            # Project overview & setup guide
│
├── gui/                                 # PyQt6 Modern Desktop Interface
│   ├── main_window.py                   # Main window orchestrator & shortcuts
│   ├── styles.py                        # Cyber-glass dark design system
│   ├── vision_window.py                 # Standalone detachable Vision window
│   ├── components/
│   │   ├── ai_orb.py                    # Multi-state animated AI Orb visualizer
│   │   ├── chat_view.py                 # Streaming chat canvas with markdown & code cards
│   │   ├── diagnostics_dialog.py        # Live hardware telemetry & microservices HUD
│   │   ├── face_enrollment_dialog.py    # Live capture, photo upload & unknown promotion UI
│   │   ├── header_bar.py                # Navigation header with compact orb & status pill
│   │   ├── input_bar.py                 # Floating capsule input bar with auto-send toggle
│   │   ├── settings_dialog.py           # Audio, Voice, Vision, Brain & General preferences
│   │   ├── vision_panel.py              # Integrated camera HUD panel
│   │   └── visualizer_overlay.py        # Ambient audio-reactive overlay
│   └── threads/
│       ├── brain_thread.py              # QThread → Brain engine (streaming + cancellation)
│       ├── listen_thread.py             # Supervised QThread → Listen microservice
│       ├── speak_thread.py              # QThread → Speak microservice (lazy load + mute)
│       └── video_thread.py              # QThread → Vision microservice
│
├── brain/                               # 🧠 Central LLM, Memory & Tool Engine
│   ├── __init__.py                      # Package exports
│   ├── __main__.py                      # CLI entrypoint (`python -m brain`)
│   ├── core.py                          # DhatriEngine — routing, orchestration, streaming
│   ├── resource_manager.py              # Live VRAM/RAM/CPU governor
│   ├── ollama_client.py                 # Thread-safe Ollama REST client + tool loop
│   ├── memory.py                        # Tier-1 sliding window + Tier-2 ChromaDB store
│   ├── persona.py                       # Static KV-cache prompt, profile & learnings store
│   ├── vision_bridge.py                 # Vision Level-1 metadata & Level-2 VLM bridge
│   ├── sentence_streamer.py             # <think> tag filter & code-safe sentence chunker
│   ├── benchmark_resources.py           # Local hardware & TTFT/VRAM benchmark script
│   ├── main.py                          # Standalone Brain + Speak interactive CLI
│   ├── tools/                           # Tool registry (Wikipedia, Datetime, Memory, System)
│   ├── tests/                           # Offline unit & integration tests
│   └── README.md
│
├── listen_microservice/                 # 🎙️ Wake Word + VAD + Speech-to-Text
│   ├── main.py                          # Supervised pipeline: stream → wake word → VAD → STT
│   ├── stream_manager.py                # PyAudio lifecycle, name resolution & reconnects
│   ├── wake_word_detector.py            # 80Hz DC-blocker & hardened OpenWakeWord wrapper
│   ├── speech_recorder.py               # Conditioned WebRTC VAD + adaptive noise floor
│   ├── transcriber.py                   # Threaded Faster-Whisper with timeout & cleanup
│   ├── diagnostics.py                   # Runtime ListenDiagnostics counters
│   ├── calibrate_wakeword.py            # Real-time mic & wake word confidence tool
│   ├── generate_wakeword.py             # Custom wake word training guide
│   ├── record_samples.py                # Pop-free positive & hard-negative sample recorder
│   ├── train_local.py                   # Local fine-tuning with validation gate
│   ├── tests/                           # Unit & pipeline tests
│   ├── requirements.txt
│   └── README.md
│
├── speak_microservice/                  # 🔊 Text-to-Speech + Voice Cloning
│   ├── main.py                          # Interactive TTS CLI
│   ├── tts_engine.py                    # MeloTTS + GPU-direct OpenVoice V2 + Smart Bypass
│   ├── text_normalizer.py               # Speech sanitization (markdown, URLs, units, symbols)
│   ├── english_g2p.py                   # Contractions, homographs, acronyms & FP16 BERT G2P
│   ├── pronunciations.json              # Custom ARPAbet lexicon (Dhatri, Hardik, tech terms)
│   ├── audio_post.py                    # DSP mastering & gapless OutputStream playback
│   ├── set_default_voice.py             # Validate & configure reference voice
│   ├── setup_env.py                     # Download OpenVoice V2 checkpoints
│   ├── test_tts.py                      # End-to-end verification script
│   ├── tests/                           # Offline unit tests
│   ├── requirements.txt
│   └── README.md
│
├── vision_microservice/                 # 👁️ Object Detection + Face Recognition
│   ├── main_vision_service.py           # Multi-threaded vision pipeline & FastAPI SSE server
│   ├── camera_manager.py                # 720p MJPG capture & auto-reconnect manager
│   ├── object_engine.py                 # YOLOE-26 / YOLO26 detector + IoU tracker
│   ├── face_engine.py                   # SCRFD-10GF + ArcFace-R50 + SQLite cache
│   ├── setup_assets.py                  # Download & verify YOLO26 + InsightFace models
│   ├── tests/                           # Unit & empirical vision tests
│   ├── requirements.txt
│   └── README.md
│
└── .github/workflows/
    └── python-app.yml                   # CI: Lint with flake8 on push/PR
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+** (3.12 supported)
- **Ollama** ([ollama.com](https://ollama.com)) for local LLM inference in the Brain microservice
- **NVIDIA GPU with CUDA** — recommended for real-time YOLOE-26, OpenVoice V2, and Ollama acceleration (CPU fallback supported)
- **PortAudio / Microphone** — working audio input device for voice wake word and speech commands

### Step 1 — Clone & Setup Environment

```bash
git clone https://github.com/Hardik01001000-code/Project-Dhatri.git
cd Project-Dhatri

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt

# Install Speak (MeloTTS + OpenVoice V2) and YOLOE CLIP text-encoder dependencies
pip install -r speak_microservice/requirements.txt
pip install "clip @ git+https://github.com/ultralytics/CLIP.git"
```

### Step 3 — Pull Local LLM & Download AI Models

```bash
# 1. Pull balanced local LLM(s) in Ollama (fits 4 GB VRAM alongside Vision & Speak)
ollama pull qwen3:1.7b
ollama pull qwen2.5:3b

# 2. Download OpenVoice V2 checkpoints for voice cloning
python speak_microservice/setup_env.py

# 3. Download YOLO26 / YOLOE-26 weights & InsightFace (SCRFD + ArcFace) ONNX models
python vision_microservice/setup_assets.py
```

> **Note:** The Faster-Whisper `base.en` STT model is downloaded automatically on first run.

### Step 4 — Configure (Optional)

```bash
# Set a custom voice for the AI to speak in
python speak_microservice/set_default_voice.py path/to/voice_sample.wav

# Calibrate or retrain your local "Dhatri" wake word
python listen_microservice/calibrate_wakeword.py
```

You can also enroll known faces directly from the GUI via **Vision HUD → `👤 Faces`** (or **Settings → Vision → Enroll / Manage Known Faces...**), or by placing photos inside `vision_microservice/known_faces/<PersonName>/`.

### Step 5 — Run

```bash
python main.py
```

This will:
1. Auto-relaunch inside `venv/` if invoked from a global Python interpreter
2. Probe CUDA availability in an isolated subprocess (falling back to CPU safely if CUDA DLLs are missing)
3. Pre-initialize the PyTorch CUDA context on the main thread
4. Launch the PyQt6 GUI with Brain, Listen, Speak, and Vision subsystems

---

## 🖥️ Modern GUI & Controls

| Control | Shortcut | Function |
|---------|----------|----------|
| **👁️ Vision HUD** | `Ctrl + Shift + V` | Toggle integrated live camera feed with YOLOE-26 / YOLO26 & ArcFace (supports pop-out detachment) |
| **🎙️ Listening** | `Ctrl + Space` | Toggle wake word detection (`"Dhatri"`) & microphone listener |
| **🔊 Voice Audio** | `Ctrl + M` | Toggle AI text-to-speech voice output on/off |
| **⏹️ Stop Speech** | `Escape` | Instantly interrupt active LLM generation and speech playback |
| **⚙️ Preferences** | `Ctrl + ,` | Open Settings modal (Audio, Voice, Vision, Brain, General) |
| **🧹 Clear Chat** | `Ctrl + L` | Reset active conversation window and restore welcome screen |
| **⚡ Diagnostics** | `F1` or `Ctrl + I` | Open live hardware telemetry & microservices status HUD |

### ✨ GUI & Pipeline Highlights
- **Sentence-Pipelined Streaming** — `BrainThread` streams tokens to `ChatView` while `SentenceStreamer` emits complete sentences directly to `SpeakThread`, minimizing time-to-first-audio.
- **Acoustic Echo Mitigation** — Microphone audio is automatically gated and flushed while Dhatri speaks (+250ms room reverb cooldown), with optional wake-word barge-in (`barge_in_enabled`).
- **TTS Text Normalizer** — Automatically strips unpronounceable markdown tags, emojis, and URLs, expands abbreviations, and replaces fenced code blocks with a spoken notification.
- **Rich Markdown & Code Cards** — AI messages render formatted markdown and syntax code cards with 1-click `Copy Code` buttons.
- **Face Enrollment Manager** — Live camera quality-gated enrollment, photo upload, unknown-capture promotion, and deletion backed by SQLite SHA-256 caching.
- **System Tray Companion** — Optional minimize-to-tray mode keeps Dhatri accessible in the background.

---

## 📖 Microservice Documentation

| Microservice | README | Description |
|-------------|--------|-------------|
| Brain | [`brain/README.md`](brain/README.md) | Hardware-adaptive Ollama engine, 3-tier memory, tools, Vision Bridge |
| Listen | [`listen_microservice/README.md`](listen_microservice/README.md) | Supervised stream manager, DC-blocked wake word, adaptive VAD, Whisper STT |
| Speak | [`speak_microservice/README.md`](speak_microservice/README.md) | MeloTTS + OpenVoice V2 voice cloning & speech text normalizer |
| Vision | [`vision_microservice/README.md`](vision_microservice/README.md) | YOLOE-26 / YOLO26 tracking, SCRFD + ArcFace recognition, FastAPI SSE |

---

## 🧪 Running Tests

Each subsystem includes an offline `unittest` suite:

```bash
python -m unittest discover -s brain/tests -v
python -m unittest discover -s listen_microservice/tests -v
python -m unittest discover -s speak_microservice/tests -v
python -m unittest discover -s vision_microservice/tests -v
```

---

## 🔐 Privacy & Security

- **Local-First Architecture** — Vision, wake word, speech-to-text, voice cloning, vector memory, and LLM inference run locally on your machine. Optional online Wikipedia lookups can be disabled via **Settings → Brain → Strict Offline Mode**.
- **Personal & Runtime Data Git-Ignored** — `config.json`, `brain/data/`, `brain/profile.json`, `brain/learnings.json`, `vision_microservice/vision_memory.db`, `known_faces/`, `unknown_faces/`, `listen_microservice/user_samples/`, and all media files (`.wav`, `.jpg`, `.png`, etc.) are excluded in `.gitignore`.

---

## 🧪 CI/CD

GitHub Actions workflow runs on every push and PR to `main`:

- **Runner:** `ubuntu-latest`, Python 3.10
- **Checks:** `flake8` linting for syntax errors, undefined names, and code complexity
- **Config:** [`.github/workflows/python-app.yml`](.github/workflows/python-app.yml)

---

## 📋 Notice Regarding AI Models

Large AI model weights are **excluded from this repository** and downloaded automatically by setup scripts or on first run:

| Component | Models | Setup / Auto-Download |
|-----------|--------|-----------------------|
| Vision | YOLO26 / YOLOE-26 + MobileCLIP2-B + SCRFD-10GF + ArcFace-R50 | `python vision_microservice/setup_assets.py` |
| Listen (STT) | Faster-Whisper `base.en` | Auto-downloaded on first run |
| Listen (Wake Word) | OpenWakeWord `dhatri.onnx` (or built-in `hey_jarvis` / `alexa`) | `record_samples.py` + `train_local.py` |
| Speak | OpenVoice V2 Checkpoints + MeloTTS | `python speak_microservice/setup_env.py` |
| Brain | Ollama local models (`qwen3:1.7b`, `qwen2.5:3b`, `qwen3:4b`) | `ollama pull <model>` |

---

## 📄 License

This project is for personal/educational use.
