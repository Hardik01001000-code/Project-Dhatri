"""PyAudio lifecycle, name-based device resolution, and stream recovery."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import pyaudio

VIRTUAL_DEVICE_KEYWORDS = (
    "wo mic",
    "cable output",
    "vb-audio",
    "virtual",
    "mapper",
    "stereo mix",
    "loopback",
)

DEFAULT_RECONNECT_BACKOFFS = (0.5, 1.0, 2.0, 4.0, 8.0, 10.0)


def is_virtual_device(name: str) -> bool:
    """Return True if a PortAudio device name looks like a virtual/loopback driver."""
    lowered = (name or "").lower()
    return any(keyword in lowered for keyword in VIRTUAL_DEVICE_KEYWORDS)


def list_input_devices(audio: Any) -> List[Dict[str, Any]]:
    """Enumerate available input microphones from a PyAudio instance."""
    devices: List[Dict[str, Any]] = []
    for idx in range(audio.get_device_count()):
        try:
            dev = audio.get_device_info_by_index(idx)
            if dev.get("maxInputChannels", 0) > 0:
                name = str(dev.get("name", f"Device {idx}"))
                devices.append(
                    {
                        "index": idx,
                        "name": name,
                        "hostApi": dev.get("hostApi", 0),
                        "defaultSampleRate": dev.get("defaultSampleRate", 16000.0),
                        "is_virtual": is_virtual_device(name),
                    }
                )
        except Exception:
            continue
    return devices


def _names_match(candidate: str, target: str) -> bool:
    """Match device names tolerating PyAudio's 31-character MME truncation."""
    cand = candidate.strip().lower()
    targ = target.strip().lower()
    if not cand or not targ:
        return False
    return cand == targ or cand.startswith(targ) or targ.startswith(cand)


def _match_by_name(
    devices: List[Dict[str, Any]],
    requested_name: str,
    requested_host_api: Optional[int],
    allow_virtual: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Find a device matching requested_name, preferring requested_host_api."""
    matches = [d for d in devices if _names_match(d["name"], requested_name)]
    if not matches:
        return None, None

    if not allow_virtual:
        hw_matches = [d for d in matches if not d["is_virtual"]]
        if not hw_matches:
            first = matches[0]
            return (
                None,
                f"Ignored virtual/loopback input device [{first['index']}] "
                f"'{first['name']}'; falling back to hardware microphone.",
            )
        matches = hw_matches

    if requested_host_api is not None:
        for dev in matches:
            if dev["hostApi"] == int(requested_host_api):
                return dev, None
    return matches[0], None


def _pick_hardware_fallback(devices: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the best non-virtual hardware microphone from available devices."""
    non_virtual = [d for d in devices if not d["is_virtual"]]
    for dev in non_virtual:
        if "realtek" in dev["name"].lower() and dev["hostApi"] == 0:
            return dev
    for dev in non_virtual:
        if "realtek" in dev["name"].lower():
            return dev
    for dev in non_virtual:
        if dev["hostApi"] == 0:
            return dev
    if non_virtual:
        return non_virtual[0]
    return devices[0] if devices else None


def resolve_input_device(
    audio: Any,
    requested_index: Optional[int] = None,
    requested_name: Optional[str] = None,
    requested_host_api: Optional[int] = None,
    allow_virtual: bool = False,
) -> Tuple[Optional[int], str, Optional[int], Optional[str]]:
    """
    Resolve a working physical microphone.

    Returns (device_index, device_name, host_api, warning_message).
    """
    devices = list_input_devices(audio)
    warnings: List[str] = []

    if requested_name:
        matched, warn = _match_by_name(
            devices, requested_name, requested_host_api, allow_virtual
        )
        if warn:
            warnings.append(warn)
        if matched is not None:
            return matched["index"], matched["name"], matched["hostApi"], None

    if requested_index is not None:
        for dev in devices:
            if dev["index"] == int(requested_index):
                if dev["is_virtual"] and not allow_virtual:
                    warnings.append(
                        f"Ignored virtual/loopback input device [{dev['index']}] "
                        f"'{dev['name']}'; falling back to hardware microphone."
                    )
                    break
                return (
                    dev["index"],
                    dev["name"],
                    dev["hostApi"],
                    "; ".join(warnings) if warnings else None,
                )

    try:
        def_info = audio.get_default_input_device_info()
        def_name = str(def_info.get("name", ""))
        def_idx = int(def_info["index"])
        def_host = def_info.get("hostApi")
        if not is_virtual_device(def_name) or allow_virtual:
            return (
                def_idx,
                def_name,
                def_host,
                "; ".join(warnings) if warnings else None,
            )
    except Exception:
        pass

    fallback = _pick_hardware_fallback(devices)
    if fallback is not None:
        return (
            fallback["index"],
            fallback["name"],
            fallback["hostApi"],
            "; ".join(warnings) if warnings else None,
        )

    return None, "System Default", None, "; ".join(warnings) if warnings else None


class StreamManager:
    """Owns PyAudio stream lifecycle, signal probing, health checks, and recovery."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 1280,
        requested_index: Optional[int] = None,
        requested_name: Optional[str] = None,
        requested_host_api: Optional[int] = None,
        allow_virtual: bool = False,
        max_reconnect_attempts: int = 10,
        shutdown_event: Optional[threading.Event] = None,
        event_callback: Optional[Callable[[str, str], None]] = None,
        pyaudio_factory: Callable[[], Any] = pyaudio.PyAudio,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.requested_index = requested_index
        self.requested_name = requested_name
        self.requested_host_api = requested_host_api
        self.allow_virtual = allow_virtual
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self.shutdown_event = shutdown_event
        self.event_callback = event_callback
        self._pyaudio_factory = pyaudio_factory

        self.audio: Any = None
        self.stream: Any = None
        self.active_index: Optional[int] = None
        self.active_name: str = "System Default"
        self.active_host_api: Optional[int] = None

        self._error_timestamps: Deque[float] = deque(maxlen=20)
        self._zero_avail_checks = 0
        self._chunks_since_health_check = 0
        self.reconnect_count = 0

    def _emit(self, msg_type: str, value: str) -> None:
        if self.event_callback:
            self.event_callback(msg_type, value)

    def open_stream(self) -> bool:
        """Initialize PyAudio, resolve hardware microphone, open and probe stream."""
        self.close()
        self.audio = self._pyaudio_factory()
        idx, name, host_api, warn = resolve_input_device(
            self.audio,
            requested_index=self.requested_index,
            requested_name=self.requested_name,
            requested_host_api=self.requested_host_api,
            allow_virtual=self.allow_virtual,
        )
        if warn:
            print(f"[Dhatri Listen] {warn}", flush=True)
            self._emit("WARN", warn)

        if not self._open_device_stream(idx, name, host_api):
            return False

        # Remember resolved physical device name so future reconnects survive index shifts
        self.requested_name = self.active_name
        self.requested_host_api = self.active_host_api
        self.requested_index = self.active_index

        self._verify_startup_signal()
        print(
            f"[Dhatri Listen] Active Microphone [{self.active_index}]: {self.active_name}",
            flush=True,
        )
        return True

    def _open_device_stream(
        self, idx: Optional[int], name: str, host_api: Optional[int]
    ) -> bool:
        """Open PyAudio input stream for the resolved device, with safe default fallback."""
        kwargs: Dict[str, Any] = {
            "format": pyaudio.paInt16,
            "channels": 1,
            "rate": self.sample_rate,
            "input": True,
            "frames_per_buffer": self.chunk_size,
        }
        if idx is not None:
            kwargs["input_device_index"] = idx

        try:
            self.stream = self.audio.open(**kwargs)
            self.active_index = idx
            self.active_name = name
            self.active_host_api = host_api
            return True
        except Exception as exc:
            print(
                f"[Dhatri Listen] Failed to open microphone [{idx}] '{name}': {exc}",
                flush=True,
            )
            if idx is None:
                return False
            # Try hardware fallback rather than blind OS default
            fallback = _pick_hardware_fallback(list_input_devices(self.audio))
            if fallback is not None and fallback["index"] != idx:
                kwargs["input_device_index"] = fallback["index"]
                try:
                    self.stream = self.audio.open(**kwargs)
                    self.active_index = fallback["index"]
                    self.active_name = fallback["name"]
                    self.active_host_api = fallback["hostApi"]
                    return True
                except Exception:
                    pass
            kwargs.pop("input_device_index", None)
            try:
                self.stream = self.audio.open(**kwargs)
                self.active_index = None
                self.active_name = "System Default"
                self.active_host_api = None
                return True
            except Exception:
                return False

    def _is_stream_flatline(self, stream: Any, chunks: int = 3) -> bool:
        """Read initial chunks and return True if audio is pure identical flatline."""
        try:
            samples = []
            for _ in range(chunks):
                raw = stream.read(self.chunk_size, exception_on_overflow=False)
                samples.append(np.frombuffer(raw, dtype=np.int16))
            combined = np.concatenate(samples)
            return float(np.std(combined.astype(np.float32))) == 0.0
        except Exception:
            return False

    def _verify_startup_signal(self) -> None:
        """Check for dead/flatline streams and attempt hardware fallback if needed."""
        if self.stream is None or not self._is_stream_flatline(self.stream):
            return

        if not self.allow_virtual:
            fallback = _pick_hardware_fallback(list_input_devices(self.audio))
            if fallback is not None and fallback["index"] != self.active_index:
                old_name = self.active_name
                try:
                    self.stream.stop_stream()
                    self.stream.close()
                except Exception:
                    pass
                if self._open_device_stream(
                    fallback["index"], fallback["name"], fallback["hostApi"]
                ):
                    msg = (
                        f"Microphone '{old_name}' produced flatline silence; "
                        f"switched to '{self.active_name}'."
                    )
                    print(f"[Dhatri Listen] {msg}", flush=True)
                    self._emit("WARN", msg)
                    self.requested_name = self.active_name
                    self.requested_host_api = self.active_host_api
                    self.requested_index = self.active_index
                    return

        msg = (
            f"Microphone '{self.active_name}' is returning pure silence "
            "(check mute switch or Windows privacy settings)."
        )
        print(f"[Dhatri Listen] WARNING: {msg}", flush=True)
        self._emit("WARN", msg)

    def read_chunk(self, num_frames: Optional[int] = None) -> Optional[bytes]:
        """Read one audio chunk with inline retry and automatic stream recovery."""
        frames = num_frames or self.chunk_size
        if self.stream is None:
            if not self.reconnect():
                return None

        for attempt in range(3):
            if self.shutdown_event and self.shutdown_event.is_set():
                return None
            try:
                chunk = self.stream.read(frames, exception_on_overflow=False)
                self._chunks_since_health_check += 1
                if self._chunks_since_health_check >= 25:
                    self._chunks_since_health_check = 0
                    if not self.health_check():
                        if not self.reconnect():
                            return None
                return chunk
            except IOError as exc:
                self._record_io_error()
                print(
                    f"[Dhatri Listen] Audio stream error (attempt {attempt + 1}/3): {exc}",
                    flush=True,
                )
                if attempt < 2:
                    self._inline_stream_kick()
                elif not self.reconnect():
                    return None
            except Exception as exc:
                print(f"[Dhatri Listen] Unexpected read error: {exc}", flush=True)
                if not self.reconnect():
                    return None
        return None

    def _record_io_error(self) -> None:
        now = time.monotonic()
        self._error_timestamps.append(now)
        while self._error_timestamps and (now - self._error_timestamps[0]) > 10.0:
            self._error_timestamps.popleft()

    def _inline_stream_kick(self) -> None:
        if self.stream is None:
            return
        try:
            self.stream.stop_stream()
            self.stream.start_stream()
        except Exception:
            time.sleep(0.02)

    def health_check(self) -> bool:
        """Verify stream activity and check for sustained IOError bursts."""
        if self.stream is None:
            return False

        now = time.monotonic()
        recent_errors = sum(1 for t in self._error_timestamps if (now - t) <= 10.0)
        if recent_errors > 5:
            return False

        try:
            if not self.stream.is_active():
                return False
            avail = self.stream.get_read_available()
            if avail < 0:
                self._zero_avail_checks += 1
            else:
                self._zero_avail_checks = 0
            return self._zero_avail_checks < 3
        except Exception:
            return False

    def drain(self) -> None:
        """Read and discard any queued frames in the audio input buffer."""
        if self.stream is None:
            return
        try:
            avail = self.stream.get_read_available()
            if avail > 0:
                self.stream.read(avail, exception_on_overflow=False)
        except Exception:
            pass

    def reconnect(self) -> bool:
        """Close and re-open the microphone stream with exponential backoff."""
        self._emit("STATE", "RECOVERING")
        self._emit("ERROR", "Microphone stream interrupted. Attempting to reconnect...")

        for attempt in range(self.max_reconnect_attempts):
            if self.shutdown_event and self.shutdown_event.is_set():
                return False

            delay = DEFAULT_RECONNECT_BACKOFFS[
                min(attempt, len(DEFAULT_RECONNECT_BACKOFFS) - 1)
            ]
            if attempt > 0:
                if self.shutdown_event:
                    if self.shutdown_event.wait(delay):
                        return False
                else:
                    time.sleep(delay)

            try:
                if self.open_stream():
                    self.reconnect_count += 1
                    self._error_timestamps.clear()
                    self._zero_avail_checks = 0
                    self._emit("STATE", "WAKEWORD")
                    return True
            except Exception as exc:
                print(
                    f"[Dhatri Listen] Reconnect attempt {attempt + 1}/"
                    f"{self.max_reconnect_attempts} failed: {exc}",
                    flush=True,
                )

        self._emit("STATE", "MIC_ERROR")
        self._emit(
            "ERROR",
            "Microphone unavailable after repeated reconnection attempts.",
        )
        return False

    def close(self) -> None:
        """Safely stop and close PyAudio stream and terminate host audio."""
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

        if self.audio is not None:
            try:
                self.audio.terminate()
            except Exception:
                pass
            self.audio = None
