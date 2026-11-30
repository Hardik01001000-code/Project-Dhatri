# 🔊 Speak Microservice

A fully offline text-to-speech engine with zero-shot voice cloning for Project Dhatri. Combines **MeloTTS** for fast English speech synthesis with **OpenVoice V2** for neural voice cloning — producing natural-sounding speech in any target voice from a single reference audio sample.

---

## Overview

The Speak Microservice converts text into speech that sounds like a specific person. Provide a short reference audio clip (5–10 seconds), and the engine will synthesize any text in that voice — with support for real-time sentence-level streaming and speech-friendly text normalization.

### Key Features

- **🔒 100% Offline** — All models run locally (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), no API calls or internet required
- **🎭 Zero-Shot Voice Cloning** — Clone any voice from a single audio sample using OpenVoice V2
- **⚡ Streaming Synthesis** — Sentence-level streaming with FP16 mixed-precision tone conversion for low-latency playback
- **📝 Speech Text Normalizer** — Strips markdown, URLs, and emojis, expands common abbreviations and symbols, and replaces code blocks with a spoken notification
- **🧠 Smart Caching** — Speaker embeddings are cached by MD5 hash to avoid recomputation
- **🎛️ GPU Accelerated** — Automatically uses NVIDIA CUDA when available, falls back to CPU

---

## Architecture

```
Input Text ──► text_normalizer.normalize_for_speech()
                      │
Input Ref Audio (.wav)┼──► 1. Speaker Embedding Extraction (MD5 cache or se_extractor)
                      │
                      ├──► 2. Base Speech Synthesis (MeloTTS, FP32)
                      │
                      └──► 3. Tone Color Conversion (OpenVoice V2, FP16 autocast on CUDA)
                                   │
                                   ▼
                            Final Audio (file or streaming chunks)
```

---

## Setup

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA recommended (CPU works but is slower)
- ~2 GB disk space for model checkpoints

### Installation

```bash
# 1. Install Python dependencies
pip install -r speak_microservice/requirements.txt

# 2. Download OpenVoice V2 model checkpoints
python speak_microservice/setup_env.py
```

This downloads and extracts `speak_microservice/checkpoints_v2/` containing:
- `converter/checkpoint.pth` — ToneColorConverter weights
- `converter/config.json` — Model configuration
- `base_speakers/ses/en-us.pth` — Base English speaker embedding

### Configure Your Voice

Provide a 5–10 second reference audio clip of the target voice:

```bash
# Option 1: Copy directly
cp /path/to/your/voice.wav speak_microservice/default_voice.wav

# Option 2: Use the helper script
python speak_microservice/set_default_voice.py /path/to/your/voice.wav
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg`

### Verify Installation

```bash
python speak_microservice/test_tts.py
```

---

## Usage

### Standalone (Interactive CLI)

```bash
python speak_microservice/main.py
```

Type any text and hear it spoken in the configured voice. Audio streams in real-time, sentence by sentence.

### Integrated (with Dhatri GUI)

`gui/threads/speak_thread.py` sanitizes outgoing sentences via `normalize_for_speech`, defers TTS VRAM loading if the app starts muted (`lazy_load_tts_when_muted`), and plays streaming audio chunks while coordinating echo-mute with `ListenThread`.

```python
from speak_microservice.tts_engine import TTSEngine
from speak_microservice.text_normalizer import normalize_for_speech

engine = TTSEngine(preload_voice="speak_microservice/default_voice.wav")
clean_text = normalize_for_speech("Hello **world**!")

for sample_rate, audio_chunk in engine.generate_stream(clean_text, "speak_microservice/default_voice.wav"):
    play_audio(audio_chunk, sample_rate)
```

---

## File Structure

```
speak_microservice/
├── main.py                  # Interactive CLI for testing TTS
├── tts_engine.py            # Core TTSEngine class (MeloTTS + OpenVoice V2)
├── text_normalizer.py       # normalize_for_speech() markdown/code/symbol sanitizer
├── set_default_voice.py     # Utility to configure reference voice
├── setup_env.py             # Downloads OpenVoice V2 checkpoints
├── test_tts.py              # End-to-end verification script
├── requirements.txt         # Python dependencies
└── README.md                # This file

# Auto-generated / local-only (git-ignored):
# ├── default_voice.wav      # Reference voice audio
# ├── checkpoints_v2/        # OpenVoice V2 model weights
# ├── embeddings_cache/      # Cached speaker embedding tensors
# └── output/                # Generated audio output directory
```
