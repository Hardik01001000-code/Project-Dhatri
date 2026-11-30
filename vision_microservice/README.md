# 👁️ Vision Microservice

A fully offline, real-time computer vision service for Project Dhatri. Performs open-vocabulary object detection/tracking using **YOLOE-26 / YOLO26 (FP16 CUDA)** and face recognition using **SCRFD-10GF + ArcFace ResNet-50 (ONNX Runtime CPU)** — streaming results via FastAPI SSE while rendering a live annotated video feed.

---

## Architecture

- **`camera_manager.py`**: Aspect-ratio-preserving 720p MJPG capture, stall detection, exponential-backoff reconnect, and health callbacks.
- **`object_engine.py`**: Direction-aware LAB CLAHE + gamma preprocessing, **YOLOE-26** open-vocabulary (`yoloe-26m-seg.pt` / `yoloe-26s-seg.pt`, default 55 curated indoor/desk classes + custom vocab via CPU-precomputed MobileCLIP2 PE cache = 0 MB CLIP GPU VRAM) & **YOLO26** closed-set COCO inference (with VRAM headroom step-down), class-calibrated confidence filtering, and SciPy IoU tracking with 2-of-3 persistence + EMA box smoothing.
- **`face_engine.py`**: `SCRFD-10GF` 5-landmark detection (with person-ROI distant-face fallback), Umeyama 112×112 similarity alignment, `ArcFace ResNet-50` (`w600k_r50.onnx`) 512-d cosine matching with ambiguity margin + temporal vote smoothing, SQLite SHA-256 embedding cache (`vision_memory.db`), and quality-gated enrollment / unknown promotion.
- **`main_vision_service.py`**: Runs GPU object detection and CPU face recognition in parallel inside `inference_worker`, drives smooth LK optical-flow display boxes at 30 FPS, and exposes FastAPI REST/SSE endpoints.

---

## Hardware Partitioning (4 GB RTX 3050 Budget)

| Component | Device | Memory Footprint | Role |
|---|---|---|---|
| **YOLOE-26m / YOLOE-26s (FP16)** | NVIDIA GPU (CUDA) | ~139 MB alloc / ~252 MB reserved (`m`) or ~59 MB / ~116 MB (`s`) @ 640px | Open-vocabulary object detection (55+ indoor/desk items + custom) |
| **YOLO26m / YOLO26s (FP16)** | NVIDIA GPU (CUDA) | ~112 MB alloc / ~160 MB reserved (`m`) or ~70 MB / ~94 MB (`s`) @ 960px | Closed-set 80-class COCO detection |
| **MobileCLIP2-B Text Encoder** | 12-Core Intel CPU | 0 MB VRAM (encoded once & disk-cached to `models/yoloe_pe_*.pt`) | Prompt embedding compiler for open-vocab classes |
| **SCRFD-10GF + ArcFace-R50** | 12-Core Intel CPU (ONNX) | 0 MB VRAM | 5-pt aligned face detection & recognition |

---

## Setup & Testing

```bash
# 1. Install dependencies
pip install -r vision_microservice/requirements.txt

# 2. Download & verify YOLO26 + InsightFace ONNX assets
python vision_microservice/setup_assets.py

# 3. Run unit & empirical integration tests
python -m unittest discover -s vision_microservice/tests -v

# 4. Run standalone service (FastAPI on :8000 + OpenCV window)
python vision_microservice/main_vision_service.py
```

---

## API Endpoints (`http://localhost:8000`)

- `GET /stream` — Per-client sequence-tracked Server-Sent Events (SSE) JSON stream.
- `GET /status` — Thread-safe latest detection snapshot (`detected_objects`, `object_counts`, `object_details`, `recognized_faces`, `face_details`, `unknown_faces_count`, `scene_events`, `telemetry`).
- `GET /health` — Live GPU, VRAM, resolution, latency, and model diagnostics.
- `GET /faces` — List enrolled people with photo and template counts.
- `POST /reload_faces` — Re-scans `known_faces/` and updates the SQLite cache without restarting.
- `POST /set_classes` — Dynamically updates YOLOE open-vocabulary target classes (`{"classes": [...]}` or comma-separated string) without restarting or loading CLIP into VRAM.

---

## File Structure

```
vision_microservice/
├── main_vision_service.py   # Multi-threaded vision pipeline, LK box smoother & FastAPI server
├── camera_manager.py        # Webcam capture, MJPG setup, aspect preservation & reconnect
├── object_engine.py         # YOLO26 / YOLOE-26 inference, PE cache & SciPy IoU tracker
├── face_engine.py           # SCRFD-10GF + ArcFace-R50 + SQLite embedding cache & enrollment
├── setup_assets.py          # Downloads & verifies YOLO26/YOLOE-26 and InsightFace ONNX models
├── requirements.txt         # Python dependencies
├── tests/                   # Unit & integration tests (unittest)
└── README.md                # This file

# Auto-generated / personal data (git-ignored):
# ├── vision_memory.db       # SQLite SHA-256 face & unknown embedding cache
# ├── models/                # YOLO/YOLOE weights, PE caches & InsightFace ONNX models
# ├── known_faces/           # Enrolled reference photos per person
# └── unknown_faces/         # Captured unrecognized face crops
```
