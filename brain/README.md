# 🧠 Project Dhatri — Split-Brain Microservice

The **Brain Microservice** implements a privacy-first **Split-Brain** cognitive architecture designed for a 4 GB VRAM Windows GPU (RTX 3050) running alongside `vision_microservice`, `listen_microservice`, and `speak_microservice`.

---

## 🏗️ Split-Brain Architecture

| Brain | Engine / SDK | Models | Role |
|---|---|---|---|
| **Local Clerk (100% Offline)** | Ollama REST (`127.0.0.1:11434`) | `qwen3.5:2b` (`temperature=0`, multimodal + Pydantic Structured Outputs) + `nomic-embed-text` | Intent routing, reminders/events/facts/TTL-memories extraction, conflict detection, SQLite retrieval, `Dhatri_Inbox/` ingestion, and Vision grounding |
| **Cloud Thinker (Air-Gapped)** | Official `google-genai` SDK | Primary: `gemini-4-hydrogen`<br>Fallback (429/Quota): `gemini-3.5-flash-lite` | Strictly stateless, memory-free general Q&A only |

### Hard Privacy Guarantees
- **Strict Air-Gap:** Data from `brain/dhatri.db`, reminders, local notes, `listen` personal outputs, `vision` frames/detections, and `Dhatri_Inbox/` is **never** sent to Gemini.
- **Fail-Closed Privacy Firewall:** Every cloud-bound prompt (including `/ask`) passes through a deterministic local Python guard checking personal/temporal triggers (`remind`, `my schedule`, `tomorrow`, etc.), personal sources, and entities stored in the `facts` table. Matched prompts are blocked with a confirmation asking to `"keep local"` or `"send to Gemini"`.
- **Zero-Hallucination SQLite Rule:** All memory retrieval queries enforce `WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP`, and a daily janitor permanently deletes expired `ephemeral` rows.

---

## 🚀 Setup Instructions

### 1. Install Python Dependencies
```powershell
.\venv\Scripts\python.exe -m pip install -r brain/requirements.txt
```

### 2. Pull Required Ollama Models Once (Local Clerk)
Install [Ollama](https://ollama.com) for Windows and pull both local models **once**:
```powershell
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
```
> **No manual Ollama launch needed afterward:** When `DHATRI_AUTO_START_OLLAMA=1` (default), Dhatri silently starts `ollama serve` in the background on launch (`CREATE_NO_WINDOW`) if port `11434` is down and stops its managed server cleanly when Dhatri closes.

### 3. Configure Gemini Free Tier (`.env`)
Copy `.env.example` to `.env` at the repository root and set your key:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
```
> `.env`, `*.db`, `credentials.json`, `token.json`, and `Dhatri_Inbox/` are excluded in `.gitignore`.

### 4. Optional: Google Cloud Personal-Mode OAuth Setup (Calendar & Tasks)
The Brain microservice runs cleanly without `credentials.json`. To enable optional Google Calendar & Tasks sync:
1. Open the [Google Cloud Console](https://console.cloud.google.com/) and create or select a personal project.
2. Go to **APIs & Services → Library** and enable:
   - **Google Calendar API**
   - **Google Tasks API**
3. Go to **APIs & Services → OAuth consent screen**:
   - Choose **External** (Personal / Testing mode — no app verification required for personal use).
   - Fill in App name (`Project Dhatri`) and support email.
   - Under **Test users**, add your own Google email address.
   - Add scopes `.../auth/calendar.events` and `.../auth/tasks`.
4. Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Desktop app**.
   - Download the JSON file and save it as `credentials.json` at the repo root (`Dhatri/credentials.json`) or `Dhatri/brain/credentials.json`.
5. Run the one-time authorization command so your browser opens and saves `token.json` locally:
   ```powershell
   .\venv\Scripts\python.exe -m brain --google-auth
   ```
6. To keep a reminder strictly local even when OAuth is configured, include `#local` in your command (e.g., `/remind Take meds at 9pm #local`).

---

## ⚡ Manual Prefix Overrides (0 ms Routing)

| Prefix | Behavior |
|---|---|
| `/remind <text>` | Forces local reminder extraction, checks schedule overlaps (saves both & warns on conflict), and syncs to Google Calendar (timed) or Google Tasks (untimed) unless `#local` is present |
| `/save <text>` | Forces local `fact` / `ephemeral` memory write into `brain/dhatri.db` |
| `/local <text>` | Forces 100% offline Local Clerk memory search + Q&A (never touches Gemini) |
| `/ask <text>` | Skips Local Clerk router (0 ms), runs deterministic Privacy Firewall, then queries Gemini statelessly if safe |

---

## 📂 `Dhatri_Inbox/` Ingestion & Background Scheduler

- **Folder Watcher (`watchdog`):** Drop `.txt`, `.md`, `.pdf` (parsed via `pymupdf`), or `.png`/`.jpg` screenshots (analyzed offline via `qwen3.5:2b`) into `Dhatri_Inbox/`. Extracted memories are stored in `brain/dhatri.db` and processed files move to `Dhatri_Inbox/processed/`.
- **Background Scheduler:** Polls pending reminders every 60 seconds, displays Windows desktop notifications via `winotify`, speaks announcements via `speak` when enabled, and runs a daily janitor to purge expired `ephemeral` rows.

---

## ▶️ Running & Testing

```powershell
# Launch full Project Dhatri GUI (Brain + Listen + Speak + Vision)
.\venv\Scripts\python.exe main.py

# Run standalone Brain + Speak CLI
.\venv\Scripts\python.exe -m brain

# Run standalone Brain FastAPI microservice (http://127.0.0.1:8001)
.\venv\Scripts\python.exe -m brain --serve

# Run automated pytest verification suite
.\venv\Scripts\python.exe -m pytest brain/tests -v
```

### FastAPI Endpoints (`--serve`, default `:8001`)
- `GET /health` — Live Split-Brain, SQLite, Ollama, Gemini & Google Sync diagnostics
- `POST /process` — Unified text/sensor endpoint (`{"text", "source", "image_b64", "visual_context"}`)
- `POST /listen` — Endpoint for `listen_microservice` transcripts
- `POST /vision` — Endpoint for `vision_microservice` image/scene payloads
- `POST /confirm` — Resolve pending Privacy Firewall confirmation (`keep local` / `send to gemini`)
- `GET /reminders` / `GET /facts` / `POST /inbox/scan` — Inspect local DB state or trigger inbox scan

---

## 📁 Module Layout

```text
brain/
├── __init__.py          # Public exports (DhatriEngine, BrainResponse, process_prompt*)
├── __main__.py          # `python -m brain` entrypoint
├── config.py            # .env loader & BrainConfig defaults
├── db.py                # SQLite (brain/dhatri.db) with FTS5 + sqlite-vec
├── local_clerk.py       # Offline Ollama client (qwen3.5:2b + nomic-embed-text)
├── cloud_thinker.py     # Stateless google-genai client (4-hydrogen -> 3.5-flash-lite)
├── router.py            # 0ms prefixes, Fail-Closed Privacy Firewall, speak formatter
├── ingestion.py         # Dhatri_Inbox watchdog (.txt, .md, .pdf, .png/.jpg)
├── google_sync.py       # Isolated Google Calendar & Tasks OAuth sync
├── scheduler.py         # 60s reminder poller (winotify + speak) & daily janitor
├── core.py              # DhatriEngine orchestrator matching GUI & microservice contracts
├── main.py              # FastAPI server (:8001) + Brain/Speak CLI
├── ollama_client.py     # Compatibility facade for SettingsDialog
├── memory.py            # Compatibility facade for SettingsDialog & DiagnosticsView
├── persona.py           # Compatibility shim for GUI HUD
├── sentence_streamer.py # Sentence splitter for SpeakThread pipelining
├── vision_bridge.py     # Local Vision context & snapshot bridge
├── requirements.txt     # Brain dependencies
├── tests/               # Offline pytest suite
└── README.md            # This file
```
