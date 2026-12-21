"""Lightweight Vision <-> Brain context helper (strictly local, never sent to Gemini)."""

from __future__ import annotations

import base64
import sys
import time
from typing import Any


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
    """Return formatted Vision detection summary when Vision is active in-process, else None."""
    vms = sys.modules.get("vision_microservice.main_vision_service")
    if vms is None:
        return None
    try:
        data = vms.get_latest_broadcast_data()
    except Exception:
        return None
    if not data or data.get("status") == "stopped":
        return None
    data_timestamp = float(data.get("timestamp", 0) or 0)
    if time.time() - data_timestamp > 10.0:
        return None
    return _format_broadcast_data(data)


def fetch_visual_context_http(base_url: str = "http://127.0.0.1:8000") -> str | None:
    """Fallback query to standalone vision_microservice FastAPI `/status` endpoint."""
    ctx, state = get_visual_status(allow_http_fallback=True, base_url=base_url)
    return ctx if state == "active_with_context" else None


def get_latest_visual_snapshot(
    allow_http_fallback: bool = True,
    base_url: str = "http://127.0.0.1:8000",
) -> tuple[dict[str, Any] | None, str]:
    """Return `(raw_broadcast_dict, state)` where state is offline | stale | active."""
    vms = sys.modules.get("vision_microservice.main_vision_service")
    data: dict[str, Any] | None = None
    if vms is not None:
        try:
            data = vms.get_latest_broadcast_data()
        except Exception:
            data = None
    elif allow_http_fallback:
        try:
            import httpx

            resp = httpx.get(f"{base_url.rstrip('/')}/status", timeout=0.5)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict):
                    data = payload
        except Exception:
            data = None

    if not data or data.get("status") == "stopped":
        return None, "offline"
    data_timestamp = float(data.get("timestamp", 0) or 0)
    if time.time() - data_timestamp > 10.0:
        return None, "stale"
    return data, "active"


def get_visual_status(
    allow_http_fallback: bool = True,
    base_url: str = "http://127.0.0.1:8000",
) -> tuple[str | None, str]:
    """Return `(formatted_context, state)` distinguishing active-empty vs camera-OFF."""
    data, state = get_latest_visual_snapshot(
        allow_http_fallback=allow_http_fallback, base_url=base_url
    )
    if state != "active" or data is None:
        return None, state
    formatted = _format_broadcast_data(data)
    if formatted:
        return formatted, "active_with_context"
    return None, "active_empty"


def get_visual_context_for_query(
    is_visual: bool,
    allow_http_fallback: bool = True,
) -> tuple[str | None, str]:
    """Return `(visual_context, state)` with explicit empty-frame text when active."""
    formatted, state = get_visual_status(allow_http_fallback=allow_http_fallback)
    if formatted:
        return formatted, state
    if not is_visual:
        return None, state
    if state == "active_empty":
        return (
            "[VISUAL CONTEXT — Camera is active, but no people or tracked objects "
            "are currently detected in frame.]",
            state,
        )
    return None, state


def capture_snapshot_base64(max_dim: int = 768) -> str | None:
    """Capture a clean unannotated camera frame as base64 JPEG for LocalClerk VLM."""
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


def is_visual_query(text: str) -> bool:
    """Return True when user text appears to ask about the live camera scene."""
    low = (text or "").lower()
    return any(
        cue in low
        for cue in (
            "what do you see",
            "what can you see",
            "look at",
            "camera",
            "in front of",
            "who is there",
            "who is this",
            "optic frame",
        )
    )
