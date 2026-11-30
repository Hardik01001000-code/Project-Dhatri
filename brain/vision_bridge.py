"""Vision <-> Brain bridge for real-time Level-1 metadata & on-demand Level-2 VLM.

Level 1: Semantic metadata injection from Vision's `latest_broadcast_data`
         (with optional HTTP `/status` fallback for standalone Vision runs).
Level 2: On-demand snapshot VLM understanding via `vms.get_latest_raw_frame()`
         and explicit Ollama model swapping (`keep_alive=0`) to stay safe on 4 GB VRAM.
"""

from __future__ import annotations

import base64
import sys
import threading
import time
from typing import Any

_VISUAL_TRIGGERS = (
    "what do you see",
    "what can you see",
    "who do you see",
    "who is here",
    "who's here",
    "who is there",
    "who's there",
    "who is sitting",
    "who is standing",
    "who is in front",
    "look at",
    "what am i",
    "what is this",
    "what's this",
    "what is that",
    "what's that",
    "do you see",
    "can you see",
    "how many people",
    "is anyone",
    "anyone there",
    "anyone here",
    "what's in front",
    "what is in front",
    "describe what",
    "what's around",
    "what is around",
    "tell me what you see",
    "what's on my",
    "what is on my",
    "read this",
    "read the text",
    "what does this say",
    "what am i holding",
    "what am i wearing",
    "what color",
    "in front of you",
    "where is my",
    "where's my",
)

_DEEP_VISUAL_TRIGGERS = (
    "read this",
    "read the text",
    "what does this say",
    "what am i holding",
    "what am i wearing",
    "what color",
    "look closely",
    "describe in detail",
    "what is written",
)


def _fetch_broadcast_data(allow_http_fallback: bool = False) -> dict[str, Any] | None:
    vms = sys.modules.get("vision_microservice.main_vision_service")
    if vms is not None:
        try:
            data = vms.get_latest_broadcast_data()
            if data and data.get("status") not in (None, "stopped"):
                return data
        except Exception:
            pass

    if allow_http_fallback:
        try:
            import httpx

            resp = httpx.get("http://127.0.0.1:8000/status", timeout=0.15)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("status") not in (None, "stopped"):
                    return data
        except Exception:
            pass
    return None


def _format_broadcast_data(data: dict[str, Any]) -> str | None:
    faces = data.get("recognized_faces", [])
    face_details = data.get("face_details", [])
    objects = data.get("detected_objects", [])
    object_counts = data.get("object_counts", {})
    object_details = data.get("object_details", [])
    unknown_count = data.get("unknown_faces_count", 0)
    scene_events = data.get("scene_events", [])

    if not faces and not objects and unknown_count == 0 and not scene_events:
        return None

    parts: list[str] = []

    if face_details and isinstance(face_details, list):
        known_strs: list[str] = []
        seen_names: set[str] = set()
        for fd in face_details:
            if not isinstance(fd, dict) or not fd.get("is_known"):
                continue
            name = str(fd.get("name", ""))
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            zone = fd.get("zone")
            prox = fd.get("proximity")
            loc = ", ".join(x for x in (zone, prox) if x)
            known_strs.append(f"{name} ({loc})" if loc else name)
        if known_strs:
            parts.append(f"Recognized faces: {', '.join(known_strs)}")
    elif faces:
        parts.append(f"Recognized faces: {', '.join(faces)}")

    if unknown_count > 0:
        unk_zones = [
            str(fd.get("zone"))
            for fd in (face_details or [])
            if isinstance(fd, dict) and not fd.get("is_known") and fd.get("zone")
        ]
        if unk_zones:
            parts.append(f"Unrecognized faces: {unknown_count} ({', '.join(unk_zones)})")
        else:
            parts.append(f"Unrecognized faces: {unknown_count}")

    if objects:
        grouped: dict[str, dict[str, Any]] = {}
        for od in (object_details or []):
            if not isinstance(od, dict):
                continue
            oname = str(od.get("name", ""))
            if not oname:
                continue
            entry = grouped.setdefault(oname, {"zones": [], "near": set()})
            if od.get("zone"):
                entry["zones"].append(str(od["zone"]))
            if od.get("near_person"):
                entry["near"].add(str(od["near_person"]))

        formatted_objs: list[str] = []
        for obj in sorted(set(objects)):
            cnt = int(object_counts.get(obj, 1)) if isinstance(object_counts, dict) else 1
            base = f"{cnt} {obj}" if cnt > 1 else obj
            meta = grouped.get(obj)
            if meta:
                hints = []
                if meta["zones"]:
                    hints.append(meta["zones"][0])
                if meta["near"]:
                    hints.append(f"near {', '.join(sorted(meta['near']))}")
                if hints:
                    base = f"{base} ({'; '.join(hints)})"
            formatted_objs.append(base)
        parts.append(f"Detected objects nearby: {', '.join(formatted_objs)}")

    if scene_events:
        parts.append(f"Recent changes: {', '.join(str(e) for e in scene_events)}")

    return "[VISUAL CONTEXT — What you currently see through your camera]\n" + " | ".join(parts)


def get_visual_context() -> str | None:
    """Return formatted Level-1 visual context when Vision is running, else None."""
    data = _fetch_broadcast_data(allow_http_fallback=False)
    if not data:
        return None
    data_timestamp = float(data.get("timestamp", 0) or 0)
    if time.time() - data_timestamp > 10.0:
        return None
    return _format_broadcast_data(data)


def get_visual_status(allow_http_fallback: bool = True) -> tuple[str | None, str]:
    """Return `(formatted_context, state)` distinguishing active-empty vs camera-OFF."""
    data = _fetch_broadcast_data(allow_http_fallback=allow_http_fallback)
    if not data:
        return None, "offline"
    data_timestamp = float(data.get("timestamp", 0) or 0)
    if time.time() - data_timestamp > 10.0:
        return None, "stale"
    formatted = _format_broadcast_data(data)
    if formatted:
        return formatted, "active_with_context"
    return None, "active_empty"


def get_visual_context_for_query(
    is_visual: bool, allow_http_fallback: bool = True
) -> str | None:
    """Return visual context plus explicit camera-OFF / empty guidance for visual queries."""
    formatted, state = get_visual_status(allow_http_fallback=allow_http_fallback)
    if formatted:
        return formatted
    if not is_visual:
        return None
    if state == "active_empty":
        return (
            "[VISUAL CONTEXT — Camera is active, but no people or tracked objects "
            "are currently detected in frame.]"
        )
    return (
        "[VISUAL CONTEXT — Camera is currently OFF. Tell the user clearly that Vision "
        "is off right now and can be enabled via the Vision toggle or Ctrl+Shift+V.]"
    )


def is_visual_query(text: str) -> bool:
    """Return True if the user's prompt asks about the live camera scene."""
    text_lower = (text or "").lower()
    return any(trigger in text_lower for trigger in _VISUAL_TRIGGERS)


def is_deep_visual_query(text: str) -> bool:
    """Return True if the user asks for OCR, colors, or fine-grained snapshot detail."""
    text_lower = (text or "").lower()
    return any(trigger in text_lower for trigger in _DEEP_VISUAL_TRIGGERS)


def capture_snapshot_base64(max_dim: int = 768) -> str | None:
    """Capture a clean unannotated camera frame resized to `max_dim` as base64 JPEG."""
    vms = sys.modules.get("vision_microservice.main_vision_service")
    if vms is None:
        return None
    try:
        import cv2

        if not vms.is_vision_active():
            return None
        frame = vms.get_latest_raw_frame()
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
            frame = cv2.resize(
                frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        return None


def analyze_snapshot_with_vlm(
    ollama_client: Any,
    user_prompt: str,
    vlm_model: str = "moondream",
    active_text_model: str | None = None,
    cancel_event: threading.Event | None = None,
) -> str | None:
    """On-demand Level-2 VLM analysis using explicit VRAM swap on 4 GB GPUs."""
    img_b64 = capture_snapshot_base64()
    if not img_b64:
        return None

    installed = ollama_client.list_models()
    if installed and not any(m.lower().startswith(vlm_model.lower()) for m in installed):
        return None

    try:
        if active_text_model and active_text_model.lower() != vlm_model.lower():
            ollama_client.unload_model(active_text_model)
        description = ollama_client.chat_vision_once(
            model=vlm_model,
            prompt=(
                "Briefly and accurately describe what you see in this webcam snapshot "
                f"to answer the user's question: {user_prompt}"
            ),
            image_b64=img_b64,
            keep_alive=0,
            cancel_event=cancel_event,
        )
        return f"[SNAPSHOT VLM OBSERVATION ({vlm_model})]\n{description}" if description else None
    except Exception as exc:
        print(f"[Brain Vision] Snapshot VLM failed (falling back to YOLO metadata): {exc}")
        return None
