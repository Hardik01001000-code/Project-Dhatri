# Project Dhatri — Agent & Engineering Guide

## 1. Repository & Microservices Architecture

Project Dhatri is a multi-modal Windows desktop AI assistant built around four modular Python microservices (`vision_microservice`, `listen_microservice`, `speak_microservice`, `brain`) coordinated in-process by a PyQt6 CyberLife FUI (`gui/`), with standalone CLI and FastAPI entrypoints.

| Component | Path | Protocol / Runtime | Hardware Target |
|---|---|---|---|
| **Entry & Config** | `main.py`, `config_manager.py` | Venv auto-relaunch, CUDA safety probe, `config.json` | Windows Python 3.12 |
| **GUI Orchestrator** | `gui/main_window.py`, `gui/threads/` | PyQt6 `QThread` + signals (`BrainThread`, `ListenThread`, `SpeakThread`, `VideoThread`) | UI / Main thread |
| **Vision** | `vision_microservice/main_vision_service.py` | In-process worker API + FastAPI SSE on `:8000` (`/status`, `/stream`, `/health`, `/faces`) | YOLOE-26/YOLO26 (CUDA FP16) + SCRFD/ArcFace (ONNX CPU) |
| **Listen** | `listen_microservice/main.py` | Thread worker (`listen_worker` + `queue.Queue`) | OpenWakeWord + WebRTC VAD + Faster-Whisper `base.en` (CPU int8) |
| **Speak** | `speak_microservice/tts_engine.py` | In-process `TTSEngine` + `GaplessAudioPlayer` + `normalize_for_speech` | MeloTTS + OpenVoice V2 (CUDA FP16 / CPU fallback) |
| **Brain** | `brain/` | In-process `DhatriEngine` (`BrainThread`) + standalone CLI (`python -m brain`) + FastAPI on `:8001` (`--serve`) | Split-Brain: Ollama Local Clerk (`qwen3.5:2b` + `nomic-embed-text`) + Air-Gapped Gemini Cloud Thinker |

**Rule:** `brain/` must plug directly into `listen_microservice`, `speak_microservice`, `vision_microservice`, and `gui/` without rewriting or breaking the sibling microservices.

---

## 2. Split-Brain Architecture (`brain/`)

### Local Clerk (100% Offline via Ollama)
- **LLM:** `qwen3.5:2b` (multimodal: text + images) via Ollama `/api/chat` using Structured Outputs (`temperature=0`, `format=<Pydantic JSON schema>`).
- **Embeddings:** `nomic-embed-text` via Ollama `/api/embed` (768-dimensional float vectors).
- **Auto-Lifecycle:** `LocalClerk.ensure_running()` silently starts local `ollama serve` (hidden window on Windows) when `127.0.0.1:11434` is down and stops only the Dhatri-spawned process on `shutdown()`.
- **Responsibilities:** Intent routing, structured extraction (`reminder | fact | ephemeral | note`), ISO-8601 date validation with injected local date/day/time, schedule conflict checks, local SQLite memory reads/writes, `Dhatri_Inbox/` ingestion (`.txt`, `.md`, `.pdf` via `pymupdf`, `.png`/`.jpg` via `qwen3.5:2b`), and vision-grounded responses.

### Cloud Thinker (Air-Gapped Free Tier via `google-genai`)
- **SDK:** Official `google-genai` Python SDK (`from google import genai`) — **never** use deprecated `google-generativeai`.
- **Primary Model:** `gemini-4-hydrogen`
- **Automatic Fallback:** `gemini-3.5-flash-lite` on HTTP `429` / `RESOURCE_EXHAUSTED` quota error.
- **Responsibilities:** General, non-personal Q&A only.

---

## 3. Hard Privacy & Engineering Boundaries (DO NOT VIOLATE)

1. **Strict Air-Gap:** NEVER send any data from `brain/dhatri.db`, local notes, reminders/schedules, `listen` personal outputs, `vision` frames/detections, or `Dhatri_Inbox/` to Gemini. Cloud calls must be 100% stateless and memory-free.
2. **Fail-Closed Privacy Firewall:** Before **any** prompt reaches `cloud_thinker.py` (including `/ask`), run the deterministic Python `PrivacyFirewall` checking personal/temporal triggers (`"remind"`, `"my schedule"`, `"tomorrow"`, etc.), personal input sources (`vision`, `inbox`), and entities stored in the `facts` table. If triggered, block the cloud call and ask the user whether to keep it local or send to Gemini anyway.
3. **0 ms Manual Overrides:** Evaluated before any LLM call:
   - `/remind <text>` — Force local reminder extraction, conflict check, save, and optional Google sync.
   - `/save <text>` — Force local memory write.
   - `/local <text>` — Force local clerk Q&A / retrieval (never cloud).
   - `/ask <text>` — Force cloud path (0 ms router bypass, still guarded by `PrivacyFirewall`).
4. **Zero-Hallucination SQLite Rule:** Single DB `brain/dhatri.db` with `FTS5` + `sqlite-vec` and three strict tables (`facts`, `ephemeral`, `reminders`). **Every** memory retrieval query touching `ephemeral` MUST include `WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP` (with UTC normalized timestamps). Expired rows must never enter LLM context.
5. **Google Sync Isolation (`brain/google_sync.py`):** Sync to Google Calendar (timed events) / Google Tasks (untimed tasks) ONLY when `sync_to_google` is `true` and the prompt does not contain `#local`. Missing `credentials.json` must degrade cleanly without error.
6. **Clean Speakable Output:** Responses emitted toward `speak_microservice` / `SpeakThread` must be clean, concise plain text without raw JSON, markdown symbols, or URLs.
7. **Secrets & Git Hygiene:** Load `GEMINI_API_KEY` from `.env` and OAuth files from `credentials.json` / `token.json`. Keep `.env`, `*.db`, `credentials.json`, `token.json`, and `Dhatri_Inbox/` in `.gitignore`.

---

## 4. Test & Lint Commands

```powershell
# Run Brain pytest suite
.\venv\Scripts\python.exe -m pytest brain/tests -v

# Run sibling microservice tests
.\venv\Scripts\python.exe -m unittest discover -s listen_microservice/tests -v
.\venv\Scripts\python.exe -m unittest discover -s speak_microservice/tests -v
.\venv\Scripts\python.exe -m unittest vision_microservice/tests/test_main_service.py -v

# Run CI lint checks (flake8)
.\venv\Scripts\python.exe -m flake8 . --exclude=.git,venv,__pycache__ --count --select=E9,F63,F7,F82 --show-source --statistics
.\venv\Scripts\python.exe -m flake8 . --exclude=.git,venv,__pycache__ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```
