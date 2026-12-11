# 🔊 Speak Microservice

A fast, fully offline English text-to-speech engine with zero-shot voice cloning for Project Dhatri. Combines an English-tuned **MeloTTS** acoustic backbone with GPU-direct **OpenVoice V2** voice conversion, custom phoneme/pronunciation normalization, and gapless streaming audio playback.

---

## Key Features

- **🔒 100% Offline** — Local inference (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) with pre-warmed FP16 BERT prosody embeddings
- **⚡ Smart 44.1 kHz Bypass + GPU-Direct VC** — Automatically skips redundant OpenVoice re-vocoding when the reference matches the active base speaker (delivering crisp 44.1 kHz audio ~3x faster and saving ~260 MB VRAM), and runs zero-copy GPU resampling when cloning a custom voice
- **🗣️ Natural Pronunciation & Prosody** — Fixes English contractions (`don't`, `I'm`, `it's`, `Dhatri's`, `Hardik's`), acronyms (`API`, `GPU`, `IT` vs `it`), homographs via POS tagging, units/currencies/versions, and prosodic pauses (`—`, `...`, `;`)
- **🎛️ Custom Lexicon (`pronunciations.json`)** — Editable ARPAbet dictionary for names (`Dhatri`, `Hardik`) and technical vocabulary
- **🔊 Gapless Lookahead Playback** — `GaplessAudioPlayer` keeps a single persistent `sounddevice.OutputStream` open with DSP leveling/fades and generation-ID barge-in cancellation

---

## Architecture

```
Input Text ──► text_normalizer.normalize_for_speech()
                      │
                      ▼
               english_g2p (contractions + pronunciations.json + POS homographs + FP16 BERT)
                      │
                      ▼
               MeloTTS VITS Acoustic Model (44.1 kHz GPU tensor)
                      │
                      ├──[Clone matches base / off]──► audio_post.postprocess_audio() @ 44.1 kHz
                      │
                      └──[Custom target voice]───────► GPU Resample + OpenVoice V2 VC ──► audio_post @ 22.05 kHz
                                                                                              │
                                                                                              ▼
                                                                                   GaplessAudioPlayer
```

---

## Files

```
speak_microservice/
├── __init__.py
├── main.py                  # Interactive CLI with GaplessAudioPlayer
├── tts_engine.py            # Core TTSEngine (smart bypass + GPU-direct OpenVoice V2)
├── text_normalizer.py       # Markdown, URL, unit, currency, path, and prosody sanitizer
├── english_g2p.py           # Contraction-aware, homograph-aware G2P & FP16 BERT aligner
├── pronunciations.json      # Custom ARPAbet lexicon (Dhatri, Hardik, tech terms)
├── audio_post.py            # DSP mastering + GaplessAudioPlayer
├── set_default_voice.py     # Transcodes, validates (>= 2s), and sets default_voice.wav
├── setup_env.py             # Streaming OpenVoice V2 checkpoint downloader
├── test_tts.py              # End-to-end synthesis & latency check
├── tests/                   # Offline unittest suite
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
python -m unittest discover -s speak_microservice/tests -v
```
