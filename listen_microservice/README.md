# 🎙️ Listen Microservice

A fully offline, self-healing, real-time voice command listener and speech-to-text engine for Project Dhatri. Handles microphone stream management, 80Hz DC conditioning, custom wake word detection, adaptive VAD recording, and Faster-Whisper transcription — all running locally with zero cloud dependencies.

---

## Overview

The Listen Microservice continuously monitors a physical microphone for the configured wake word (default **`"Dhatri"`**, or built-in fallbacks like `"hey_jarvis"` / `"alexa"`). Once triggered, it captures speech with an adaptive noise-floor VAD, drains the mic stream during background transcription to prevent buffer overflows, and emits structured state, text, warning, and diagnostic events.

### Key Features

- **🔒 100% Offline** — No cloud APIs, no telemetry, no internet required
- **🛡️ Self-Healing Audio Pipeline** — Name + HostAPI mic resolution, virtual/loopback device exclusion (`CABLE Output`, `WO Mic`), flatline startup probe, stream health checks, and exponential-backoff reconnection
- **🎛️ 80Hz High-Pass DC Conditioning** — Stateful Butterworth DC-blocker (`AudioConditioner`) strips hardware DC bias & rumble before OpenWakeWord, RMS metering, and WebRTC VAD
- **🗣️ Hardened Wake Word Engine** — Multi-frame `patience` gating, optional Silero VAD gate, fast zero-flush (avoids `owwModel.reset()` CPU stalls & 400ms blind spots), cooldown lockout, and phantom-trigger auto-raise
- **⚡ Non-Blocking Multilingual STT** — VRAM-aware Faster-Whisper (`large-v3-turbo` / `small` on CUDA `int8` with `base.en` CPU fallback) executed in a timeout-guarded background executor while continuously draining the mic stream
- **🌐 Multilingual + Gen-Z Slang** — Supports English, Telugu, Tenglish code-switching, optional Hindi, and curated slang hotwords (`slang_lexicon.json`)
- **🧹 Anti-Hallucination & Cleanup** — Language probability check, Unicode repetition detection, dynamic wake-word prefix stripping (`clean_transcribed_prompt`), and `MISSED` feedback on empty long utterances

---

## Architecture

```
┌─────────────┐     wake word      ┌─────────────┐     silence       ┌──────────────┐
│   WAKEWORD  │ ──── detected ───► │  RECORDING   │ ── threshold ──► │  PROCESSING  │
│  (Listening) │   (patience +     │  (Adaptive   │  / max duration   │ (Async STT + │
│             │     cooldown)      │   VAD/RMS)   │                   │ stream drain)│
└──────┬──────┘                    └─────────────┘                   └──────┬───────┘
       ▲                                                                    │
       └─────────────────── flush & cooldown reset ─────────────────────────┘
       │
       ▼ (on IOError / device dropout)
┌──────────────┐   backoff retry   ┌──────────────┐
│  RECOVERING  │ ──── success ───► │   WAKEWORD   │  (or MIC_ERROR if exhausted)
└──────────────┘                   └──────────────┘
```

### Reliability & Failure Recovery

| Component | Responsibility | Recovery / Safeguard |
|----------|----------------|----------------------|
| `StreamManager` | PyAudio lifecycle & device selection | Matches saved `input_device_name` + `hostApi`; rejects virtual loopback cables; checks startup variance; reconnects with exponential backoff |
| `AudioConditioner` | 80Hz 2nd-order Butterworth high-pass filter | Strips DC bias & low-frequency hum consistently across streaming chunks and offline training |
| `WakeWordDetector` | OpenWakeWord wrapper (`dhatri.onnx` / built-ins) | Uses multi-frame `patience`, fast silence `flush()`, 3-frame re-arm guard, post-utterance cooldown, and phantom-trigger threshold boost |
| `SpeechRecorder` | WebRTC VAD + rolling ambient noise floor | Scales `effective_min_speech_rms` to `max(base, ambient_median * 2.5)`, extends silence timeout on >5s utterances, discards sub-floor noise |
| `Transcriber` | Threaded Faster-Whisper (`base.en`) | 10s timeout watchdog (`concurrent.futures`), `ModelStatus` state machine with lazy reload, repetition/language-prob hallucination filters |
| `ListenDiagnostics` | Telemetry snapshot (`DIAG` events) | Exposes active mic, ambient RMS, trigger/false-trigger counts, STT status, and latency to `DiagnosticsDialog` |

---

## Models & Libraries

| Component | Library | Details |
|-----------|---------|---------|
| Wake Word Engine | `openwakeword` | Custom `dhatri.onnx` model (supports `hey_jarvis`, `alexa`, `hey_mycroft` fallbacks & optional `.pkl` verifier) |
| Signal Conditioning | `scipy` | 80Hz SOS Butterworth high-pass filter (`AudioConditioner`) |
| Voice Activity Detection | `webrtcvad` | Aggressiveness mode 2 + adaptive conditioned `MIN_SPEECH_RMS` |
| Speech-to-Text | `faster-whisper` | `base.en` model, CPU, `int8` quantization, `beam_size=2` |
| Audio Capture | `pyaudio` | 16kHz, mono, 16-bit PCM |
| Local Training | `torch` + `onnxruntime` | Fine-tunes `DhatriClassifier` with automated validation gate |

---

## Setup & Training

### Installation

```bash
pip install -r listen_microservice/requirements.txt
```

### Calibrate & Train Custom `"Dhatri"` Wake Word

```bash
# 1. Test live microphone levels and wake-word scores
python listen_microservice/calibrate_wakeword.py

# 2. Record clean, pop-free positive samples & personal hard negatives
python listen_microservice/record_samples.py

# 3. Fine-tune models/dhatri.onnx behind automated validation gating
python listen_microservice/train_local.py
```

For additional Colab / Porcupine guidance, run:

```bash
python listen_microservice/generate_wakeword.py
```

---

## Usage & Configuration

### Standalone & Tests

```bash
# Run standalone listener (prints transcriptions to stdout)
python listen_microservice/main.py

# Run unit & pipeline tests
python -m unittest discover -s listen_microservice/tests -v
```

### Integrated (with Dhatri GUI)

`gui/threads/listen_thread.py` supervises `listen_worker` (auto-restarting up to `worker_max_restarts` times within `worker_restart_window_sec`) and forwards `STATE`, `TEXT`, `RMS`, `WARN`, `ERROR`, `MISSED`, and `DIAG` messages.

### Configuration (`config.json` → `"audio"`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `input_device_index` / `input_device_name` | `null` | Preferred hardware microphone (resolved by name + HostAPI; virtual cables excluded) |
| `wake_word_model` | `"dhatri.onnx"` | Custom `.onnx` file in `models/` or built-in (`"hey_jarvis"`, `"alexa"`, `"hey_mycroft"`) |
| `wake_word_threshold` | `0.3` | OpenWakeWord confidence threshold |
| `wake_word_patience` | `2` | Consecutive 80ms frames required before triggering |
| `wake_word_vad_threshold` | `0.0` | Optional OpenWakeWord Silero VAD gate (`0.0` = disabled) |
| `wake_word_cooldown_sec` | `1.5` | Post-utterance lockout before re-arming |
| `silence_threshold` | `1.4` | Seconds of silence to finalize recording |
| `min_speech_rms` | `180.0` | Baseline minimum conditioned RMS for speech |
| `adaptive_noise_floor` | `true` | Scale speech floor dynamically from rolling ambient median RMS |
| `enable_dc_blocker` | `true` | Enable 80Hz high-pass DC conditioning |
| `barge_in_enabled` | `false` | Allow wake-word interruption during TTS playback (best with headphones/AEC) |
| `transcription_timeout_sec` | `10.0` | Timeout for Faster-Whisper inference |
| `stt_profile` | `"auto"` | `"auto"` (VRAM-gated CUDA), `"turbo_gpu"`, `"balanced_gpu"`, or `"cpu_fast"` |
| `stt_languages` | `["en", "te"]` | Recognized languages (`"en"`, `"te"`, optional `"hi"`) |
| `stt_slang_hotwords_enabled` | `true` | Inject `slang_lexicon.json` + custom hotwords and style prompt |

### Pre-Cache Multilingual Models (One-Time Online Setup)

```bash
.\venv\Scripts\python.exe listen_microservice/download_models.py
```

---

## File Structure

```
listen_microservice/
├── main.py                  # Supervised orchestrator: stream → wake word → VAD → STT
├── stream_manager.py        # PyAudio lifecycle, name-based resolution & reconnects
├── wake_word_detector.py    # 80Hz DC-blocker & OpenWakeWord patience/cooldown wrapper
├── speech_recorder.py       # Conditioned WebRTC VAD & adaptive noise-floor recorder
├── transcriber.py           # Threaded Faster-Whisper with timeout & hallucination filter
├── diagnostics.py           # ListenDiagnostics telemetry counters
├── calibrate_wakeword.py    # Interactive mic + wake word diagnostic tool
├── generate_wakeword.py     # Instructions for training custom wake word
├── record_samples.py        # Record pop-free positive & negative voice samples
├── train_local.py           # Local fine-tuning with automated validation gate
├── requirements.txt         # Python dependencies
├── tests/                   # Unit & integration tests (unittest)
└── README.md                # This file

# Auto-generated / local-only (git-ignored):
# ├── models/                # dhatri.onnx & Faster-Whisper model cache
# └── user_samples/          # Personal positive & negative WAV recordings
```
