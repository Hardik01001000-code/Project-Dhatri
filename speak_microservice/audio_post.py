"""Audio post-processing DSP and persistent gapless SoundDevice playback."""

from __future__ import annotations

from collections import deque
import math
import threading
from typing import Any, Callable

import numpy as np

_SCIPY_IMPORT_LOCK = threading.Lock()


def _resample_for_device(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono float32 audio cleanly when hardware rejects source sample rate."""
    if audio.size == 0 or src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return audio
    try:
        with _SCIPY_IMPORT_LOCK:
            from scipy.signal import resample_poly

        divisor = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // divisor
        down = int(src_sr) // divisor
        return resample_poly(audio, up, down).astype(np.float32, copy=False)
    except Exception:
        new_len = max(1, int(round(audio.size * (float(dst_sr) / float(src_sr)))))
        old_x = np.linspace(0.0, 1.0, audio.size, dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        return np.interp(new_x, old_x, audio).astype(np.float32)


def _candidate_stream_configs(
    sd_mod: Any, dev_idx: int | None, sample_rate: int
) -> list[tuple[int | None, int, int]]:
    """Build ordered ``(device, samplerate, channels)`` candidates for output fallback."""
    rates: list[int] = [int(sample_rate)]
    try:
        info = sd_mod.query_devices(dev_idx, kind="output")
        if isinstance(info, dict) and info.get("default_samplerate"):
            dsr = int(round(float(info["default_samplerate"])))
            if dsr > 0 and dsr not in rates:
                rates.append(dsr)
    except Exception:
        pass
    for fallback_sr in (48000, 44100):
        if fallback_sr not in rates:
            rates.append(fallback_sr)

    candidates: list[tuple[int | None, int, int]] = []
    for sr in rates:
        candidates.append((dev_idx, sr, 1))
        candidates.append((dev_idx, sr, 2))
    if dev_idx is not None:
        candidates.extend(
            [
                (None, int(sample_rate), 1),
                (None, int(sample_rate), 2),
                (None, 48000, 1),
                (None, 48000, 2),
            ]
        )
    return candidates


def postprocess_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    trim_silence: bool = True,
    target_rms: float = 0.095,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """
    Clean synthesized speech for gapless, click-free, consistent playback.

    - Removes NaNs/Infs and DC offset (plus subtle 55 Hz high-pass when SciPy is present)
    - Trims excess leading/trailing dead air while preserving natural breath padding
    - Gently levels RMS loudness across sentences with soft peak limiting
    - Applies raised-cosine fade-in / fade-out to eliminate boundary clicks
    """
    if audio is None:
        return np.zeros(0, dtype=np.float32)

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.95, neginf=-0.95)
    arr = arr - float(np.mean(arr))

    # Subtle 55 Hz high-pass suppresses VITS sub-bass DC drift without thinning voice body
    hp_applied = False
    if sample_rate >= 8000 and arr.size > 64:
        try:
            with _SCIPY_IMPORT_LOCK:
                from scipy.signal import butter, sosfilt

            sos = butter(2, 55.0 / (0.5 * sample_rate), btype="highpass", output="sos")
            arr = sosfilt(sos, arr).astype(np.float32)
            hp_applied = True
        except Exception:
            hp_applied = False

    if trim_silence and arr.size > int(0.08 * sample_rate):
        trim_basis = arr if hp_applied else (arr - float(np.median(arr)))
        peak = float(np.max(np.abs(trim_basis)))
        if peak > 1e-4:
            thresh = max(0.002, peak * 0.01)
            active = np.flatnonzero(np.abs(trim_basis) > thresh)
            if active.size > 0:
                pre_pad = int(0.018 * sample_rate)
                post_pad = int(0.032 * sample_rate)
                start = max(0, int(active[0]) - pre_pad)
                end = min(arr.size, int(active[-1]) + post_pad + 1)
                arr = arr[start:end]
        if arr.size and not hp_applied:
            arr = arr - float(np.mean(arr))

    # Gentle RMS leveling with clamped gain so quiet breaths aren't over-boosted
    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    if rms > 1e-4 and target_rms > 0:
        gain = max(0.65, min(1.55, target_rms / rms))
        arr = arr * gain

    # Soft knee limiter above 0.85 -> bounded safely under 0.96
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.85:
        arr = np.where(
            np.abs(arr) > 0.85,
            np.sign(arr) * (0.85 + 0.11 * np.tanh((np.abs(arr) - 0.85) / 0.15)),
            arr,
        ).astype(np.float32)

    fade_samples = min(arr.size // 4, max(1, int(sample_rate * fade_ms / 1000.0)))
    if fade_samples > 1:
        t = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t))
        arr[:fade_samples] *= fade_in
        arr[-fade_samples:] *= fade_in[::-1]

    return np.ascontiguousarray(arr, dtype=np.float32)


def resolve_output_device(
    sd_mod: Any,
    device_index: int | None = None,
    device_name: str | None = None,
    host_api: int | None = None,
) -> int | None:
    """Resolve an output device index by `(name, host_api)` first, falling back to index."""
    try:
        devices = sd_mod.query_devices()
    except Exception:
        return device_index

    if device_name:
        target = device_name.strip().lower()
        for idx, dev in enumerate(devices):
            if dev.get("max_output_channels", 0) <= 0:
                continue
            name_low = str(dev.get("name", "")).lower()
            if name_low == target or name_low.startswith(target):
                if host_api is None or int(dev.get("hostapi", -1)) == int(host_api):
                    return idx

    if device_index is not None:
        try:
            idx = int(device_index)
            if 0 <= idx < len(devices) and devices[idx].get("max_output_channels", 0) > 0:
                return idx
        except (TypeError, ValueError):
            pass
    return None


class GaplessAudioPlayer:
    """
    Persistent background audio player using a single open OutputStream.

    Eliminates per-sentence PortAudio driver open/close latency and boundary clicks,
    and supports atomic generation-ID cancellation for instant barge-in / Escape.
    """

    def __init__(
        self,
        *,
        maxsize: int = 16,
        device_index: int | None = None,
        device_name: str | None = None,
        host_api: int | None = None,
        on_idle: Callable[[], None] | None = None,
        on_rms: Callable[[float], None] | None = None,
    ) -> None:
        self._maxsize = max(1, int(maxsize))
        self._queue: deque[tuple[int, int, np.ndarray]] = deque()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._generation = 0
        self._playing = False
        self._running = False
        self._thread: threading.Thread | None = None

        self._device_index = device_index
        self._device_name = device_name
        self._host_api = host_api
        self._device_dirty = False
        self._on_idle = on_idle
        self._on_rms = on_rms

        self._sd: Any = None
        self._stream: Any = None
        self._stream_sr: int | None = None
        self._stream_input_sr: int | None = None
        self._stream_channels: int = 1
        self._stream_dev: int | None = None

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._playing or bool(self._queue)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="dhatri-audio-player"
        )
        self._thread.start()

    def set_output_device(
        self,
        device_index: int | None = None,
        device_name: str | None = None,
        host_api: int | None = None,
    ) -> None:
        with self._lock:
            self._device_index = device_index
            self._device_name = device_name
            self._host_api = host_api
            self._device_dirty = True

    def enqueue(self, sample_rate: int, chunk: np.ndarray, gen_id: int) -> bool:
        """Queue an audio chunk if `gen_id` is still active. Returns True if queued."""
        with self._cond:
            self._cond.wait_for(
                lambda: len(self._queue) < self._maxsize
                or not self._running
                or gen_id != self._generation
            )
            if not self._running or gen_id != self._generation:
                return False
            self._queue.append((gen_id, int(sample_rate), chunk))
            self._cond.notify_all()
            return True

    def interrupt(self) -> int:
        """Invalidate current utterance generation, flush queue, and abort active stream."""
        with self._cond:
            self._generation += 1
            new_gen = self._generation
            self._queue.clear()
            stream = self._stream
            sd_mod = self._sd
            self._cond.notify_all()

        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            self._close_stream()
        elif sd_mod is not None:
            try:
                sd_mod.stop()
            except Exception:
                pass
        return new_gen

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        """Block until all queued audio has finished playing (or interrupted)."""
        with self._cond:
            return self._cond.wait_for(
                lambda: (not self._playing and not self._queue) or not self._running,
                timeout=timeout,
            )

    def stop(self, timeout: float = 3.0) -> None:
        self.interrupt()
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._close_stream()

    def _close_stream(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._stream_sr = None
            self._stream_input_sr = None
            self._stream_channels = 1
            self._stream_dev = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _ensure_stream(self, sd_mod: Any, sample_rate: int):
        with self._lock:
            dirty = self._device_dirty
            dev_idx = resolve_output_device(
                sd_mod, self._device_index, self._device_name, self._host_api
            )
            need_reopen = (
                dirty
                or self._stream is None
                or self._stream_input_sr != sample_rate
                or self._stream_dev != dev_idx
                or not getattr(self._stream, "active", False)
            )
            self._device_dirty = False

        if not need_reopen:
            return self._stream

        self._close_stream()
        last_exc: Exception | None = None
        for cand_dev, cand_sr, cand_ch in _candidate_stream_configs(
            sd_mod, dev_idx, sample_rate
        ):
            try:
                stream = sd_mod.OutputStream(
                    samplerate=cand_sr,
                    channels=cand_ch,
                    dtype="float32",
                    device=cand_dev,
                    blocksize=1024,
                )
                stream.start()
                with self._lock:
                    self._stream = stream
                    self._stream_sr = cand_sr
                    self._stream_input_sr = sample_rate
                    self._stream_channels = cand_ch
                    self._stream_dev = dev_idx
                return stream
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            print(f"[Dhatri Speak] OutputStream fallback exhausted: {last_exc}")
        return None

    def _play_chunk(
        self, sd_mod: Any, gen_id: int, sample_rate: int, chunk: np.ndarray
    ) -> None:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return

        stream = self._ensure_stream(sd_mod, sample_rate)
        if stream is None:
            with self._lock:
                if gen_id != self._generation:
                    return
                dev = resolve_output_device(
                    sd_mod, self._device_index, self._device_name, self._host_api
                )
            for cand_dev, cand_sr, cand_ch in _candidate_stream_configs(
                sd_mod, dev, sample_rate
            ):
                try:
                    play_arr = _resample_for_device(arr, sample_rate, cand_sr)
                    if cand_ch == 2:
                        play_arr = np.column_stack((play_arr, play_arr))
                    sd_mod.play(play_arr, cand_sr, device=cand_dev)
                    sd_mod.wait()
                    return
                except Exception:
                    continue
            return

        with self._lock:
            target_sr = int(self._stream_sr or sample_rate)
            channels = int(self._stream_channels or 1)
        play_arr = _resample_for_device(arr, int(sample_rate), target_sr)

        block = max(1024, int(target_sr * 0.04))
        for offset in range(0, play_arr.size, block):
            with self._lock:
                if not self._running or gen_id != self._generation:
                    return
            slice_arr = play_arr[offset : offset + block]
            if self._on_rms is not None:
                try:
                    rms_val = float(np.sqrt(np.mean(slice_arr * slice_arr))) * 32768.0
                    self._on_rms(rms_val)
                except Exception:
                    pass
            frame = (
                slice_arr.reshape(-1, 1)
                if channels == 1
                else np.column_stack((slice_arr, slice_arr))
            )
            try:
                stream.write(frame)
            except Exception:
                self._close_stream()
                raise

    def _worker_loop(self) -> None:
        try:
            import sounddevice as sd_mod
        except ImportError:
            with self._cond:
                self._running = False
                self._queue.clear()
                self._cond.notify_all()
            return

        with self._lock:
            self._sd = sd_mod

        while True:
            with self._cond:
                self._cond.wait_for(lambda: bool(self._queue) or not self._running)
                if not self._running and not self._queue:
                    break
                gen_id, sample_rate, chunk = self._queue.popleft()
                should_play = self._running and gen_id == self._generation
                self._playing = should_play
                self._cond.notify_all()

            if should_play:
                try:
                    self._play_chunk(sd_mod, gen_id, sample_rate, chunk)
                except Exception as exc:
                    with self._lock:
                        stale = gen_id != self._generation or not self._running
                    if not stale:
                        print(f"[Dhatri Speak] Playback error: {exc}")

            notify_idle = False
            with self._cond:
                self._playing = False
                if not self._queue:
                    notify_idle = True
                self._cond.notify_all()
            if notify_idle and self._on_idle is not None:
                try:
                    self._on_idle()
                except Exception:
                    pass
