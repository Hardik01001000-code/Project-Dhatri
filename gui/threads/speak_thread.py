"""Non-blocking TTS QThread with lookahead pipelining and generation-ID cancellation."""

from __future__ import annotations

import os
import queue
import threading
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

from gui.threads._import_guard import ML_IMPORT_LOCK, ensure_transformers_ready, preimport_base_ml

from config_manager import config
from speak_microservice.audio_post import GaplessAudioPlayer
from speak_microservice.text_normalizer import normalize_for_speech


class SpeakThread(QThread):
    """Background QThread driving TTSEngine + GaplessAudioPlayer for real-time voice output."""

    speaking_started = pyqtSignal()
    speaking_finished = pyqtSignal()
    speaking_rms = pyqtSignal(float)
    status_signal = pyqtSignal(str, str)  # (status, detail)

    def __init__(self) -> None:
        super().__init__()
        self.text_queue: queue.Queue = queue.Queue()
        self._state_lock = threading.Lock()
        self._run_flag = True
        self._generation = 0
        self._synthesizing = False
        self.is_speaking = False
        self.engine = None
        self._load_failed = False

        self._speak_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "speak_microservice",
        )
        configured_voice = config.get("voice", "default_voice", "default_voice.wav")
        self.default_voice_path = self._resolve_voice_path(configured_voice)
        self.is_muted = bool(config.get("voice", "is_muted", False))

        self.player = GaplessAudioPlayer(
            maxsize=16,
            device_index=config.get("audio", "output_device_index"),
            device_name=config.get("audio", "output_device_name"),
            host_api=config.get("audio", "output_device_host_api"),
            on_idle=self._on_player_idle,
            on_rms=self._on_player_rms,
        )

    def _resolve_voice_path(self, configured_voice: str) -> str:
        if not configured_voice:
            return os.path.join(self._speak_dir, "default_voice.wav")
        if os.path.isabs(configured_voice):
            return configured_voice
        return os.path.join(self._speak_dir, configured_voice)

    def _get_effective_voice_path(self) -> str | None:
        if os.path.exists(self.default_voice_path):
            return self.default_voice_path
        for fallback_name in ("default_voice.wav", "test_reference.wav"):
            cand = os.path.join(self._speak_dir, fallback_name)
            if os.path.exists(cand):
                return cand
        return None

    def _on_player_rms(self, rms: float) -> None:
        if self._run_flag and not self.is_muted:
            self.speaking_rms.emit(rms)

    def _on_player_idle(self) -> None:
        self._refresh_speaking_state()

    def is_active(self) -> bool:
        """Return True while synthesizing, playing buffered audio, or queued to speak."""
        player_busy = self.player.is_busy
        with self._state_lock:
            return (
                self._run_flag
                and not self.is_muted
                and (self._synthesizing or player_busy or not self.text_queue.empty())
            )

    def _refresh_speaking_state(self) -> None:
        player_busy = self.player.is_busy
        emit_signal: str | None = None
        with self._state_lock:
            active = (
                self._run_flag
                and not self.is_muted
                and (self._synthesizing or player_busy or not self.text_queue.empty())
            )
            if active and not self.is_speaking:
                self.is_speaking = True
                emit_signal = "started"
            elif not active and self.is_speaking:
                self.is_speaking = False
                emit_signal = "finished"

        if emit_signal == "started":
            self.speaking_started.emit()
        elif emit_signal == "finished":
            self.speaking_finished.emit()

    def reset_interrupt(self) -> None:
        """Retained for turn-boundary compatibility; generation IDs prevent stale playback races."""
        return None

    def speak(self, text: str) -> None:
        """Normalize and queue text tagged with the active utterance generation."""
        with self._state_lock:
            if self.is_muted or not self._run_flag:
                return
            gen_id = self._generation

        cleaned = normalize_for_speech(text)
        if cleaned:
            self.text_queue.put((gen_id, cleaned))

    def interrupt(self) -> None:
        """Immediately abort active speech, flush queues, and bump utterance generation."""
        emit_finished = False
        with self._state_lock:
            self._generation += 1
            self._synthesizing = False
            while not self.text_queue.empty():
                try:
                    self.text_queue.get_nowait()
                except queue.Empty:
                    break
            if self.is_speaking:
                self.is_speaking = False
                emit_finished = True

        self.player.interrupt()
        if emit_finished:
            self.speaking_finished.emit()

    def set_muted(self, muted: bool) -> None:
        with self._state_lock:
            self.is_muted = bool(muted)
            loaded = self.engine is not None
            failed = self._load_failed
        config.set("voice", "is_muted", bool(muted))
        if muted:
            self.interrupt()
            self.status_signal.emit(
                "muted" if loaded else "muted_lazy",
                "Voice synthesis muted." if loaded else "Voice muted (load deferred to save VRAM).",
            )
        elif failed:
            self.status_signal.emit("error", "TTS engine failed to initialize.")
        elif loaded:
            self.status_signal.emit("online", "Voice synthesis ready.")
        else:
            self.status_signal.emit("loading", "Loading voice synthesis models...")

    def set_voice(self, voice_path: str) -> None:
        """Update the cloned reference voice while preserving external paths in config."""
        resolved = self._resolve_voice_path(voice_path)
        if not os.path.exists(resolved):
            return

        self.default_voice_path = resolved
        norm_resolved = os.path.normcase(os.path.abspath(resolved))
        norm_speak_dir = os.path.normcase(os.path.abspath(self._speak_dir))
        if os.path.dirname(norm_resolved) == norm_speak_dir:
            stored_val = os.path.basename(resolved)
        else:
            stored_val = os.path.abspath(resolved)
        config.set("voice", "default_voice", stored_val)

        if self.engine is not None:
            try:
                self.engine.get_target_speaker_embedding(resolved)
            except Exception as exc:
                print(f"[Dhatri Speak] Warning pre-warming voice: {exc}")

    def reload_config(self) -> None:
        """Apply live audio output device and voice synthesis settings."""
        self.player.set_output_device(
            device_index=config.get("audio", "output_device_index"),
            device_name=config.get("audio", "output_device_name"),
            host_api=config.get("audio", "output_device_host_api"),
        )
        if self.engine is not None:
            self.engine.configure(
                base_speaker=config.get("voice", "base_speaker", "EN-US"),
                clone_mode=config.get("voice", "clone_mode", "auto"),
                sdp_ratio=config.get("voice", "sdp_ratio", 0.45),
                noise_scale=config.get("voice", "noise_scale", 0.65),
                noise_scale_w=config.get("voice", "noise_scale_w", 0.85),
                vc_tau=config.get("voice", "vc_tau", 0.55),
            )

    def get_diagnostics(self) -> dict[str, Any]:
        """Return live Speak status and engine latency metrics."""
        if self.engine is None:
            status = "Muted (Lazy)" if self.is_muted else ("Error" if self._load_failed else "Loading...")
            return {
                "status": status,
                "loaded": False,
                "is_muted": self.is_muted,
                "voice": os.path.basename(self.default_voice_path),
                "base_speaker": config.get("voice", "base_speaker", "EN-US"),
                "clone_mode": config.get("voice", "clone_mode", "auto"),
            }
        diag = self.engine.get_diagnostics()
        diag["loaded"] = True
        diag["status"] = "Muted" if self.is_muted else "Active"
        diag["is_muted"] = self.is_muted
        diag["voice"] = os.path.basename(self.default_voice_path)
        return diag

    def _ensure_engine_loaded(self) -> bool:
        """Lazily import and load TTSEngine on demand (saves import time & VRAM when muted)."""
        if self.engine is not None:
            return True
        if self._load_failed:
            return False

        voice_path = self._get_effective_voice_path()
        if voice_path is None:
            print(
                f"[Dhatri Speak] Warning: no reference voice found at {self.default_voice_path}; "
                "falling back to direct base speaker."
            )

        print("[Dhatri Speak] Initializing TTS Engine...")
        self.status_signal.emit("loading", "Loading MeloTTS + OpenVoice V2...")
        try:
            import time as _time

            _time.sleep(0.05)
            with ML_IMPORT_LOCK:
                preimport_base_ml()
                ensure_transformers_ready()
                from speak_microservice.english_g2p import install_english_only_melo_stubs

                install_english_only_melo_stubs()
                from melo.api import TTS  # noqa: F401
                from openvoice.api import ToneColorConverter  # noqa: F401
                from speak_microservice.tts_engine import TTSEngine

            self.engine = TTSEngine(
                preload_voice=voice_path,
                base_speaker=config.get("voice", "base_speaker", "EN-US"),
                clone_mode=config.get("voice", "clone_mode", "auto"),
                sdp_ratio=float(config.get("voice", "sdp_ratio", 0.45)),
                noise_scale=float(config.get("voice", "noise_scale", 0.65)),
                noise_scale_w=float(config.get("voice", "noise_scale_w", 0.85)),
                vc_tau=float(config.get("voice", "vc_tau", 0.55)),
            )
            print("[Dhatri Speak] TTS Engine ready!")
            self.status_signal.emit(
                "muted" if self.is_muted else "online",
                "Voice synthesis muted." if self.is_muted else "MeloTTS + OpenVoice V2 ready.",
            )
            return True
        except Exception as exc:
            print(f"[Dhatri Speak] Error starting TTS Engine: {exc}")
            self._load_failed = True
            self.status_signal.emit("error", f"TTS load failed: {exc}")
            return False

    def _is_generation_valid(self, gen_id: int) -> bool:
        with self._state_lock:
            return self._run_flag and not self.is_muted and gen_id == self._generation

    def run(self) -> None:
        self.player.start()
        lazy_muted = bool(config.get("brain", "lazy_load_tts_when_muted", True))
        if self.is_muted and lazy_muted:
            print("[Dhatri Speak] Voice is muted — deferring TTS import & VRAM load until unmuted.")
            self.status_signal.emit("muted_lazy", "Voice muted (load deferred to save VRAM).")
        else:
            self._ensure_engine_loaded()

        while self._run_flag:
            try:
                if not self.is_muted and self.engine is None and not self._load_failed:
                    self._ensure_engine_loaded()

                item = self.text_queue.get(timeout=0.1)
                if item is None:
                    break

                gen_id, text = item
                if not text or not str(text).strip() or not self._is_generation_valid(gen_id):
                    continue

                with self._state_lock:
                    if not self._run_flag or self.is_muted or gen_id != self._generation:
                        continue
                    self._synthesizing = True
                self._refresh_speaking_state()

                try:
                    if not self._ensure_engine_loaded():
                        continue
                    speed = float(config.get("voice", "speed", 1.0))
                    voice_ref = self._get_effective_voice_path()
                    for sample_rate, audio_chunk in self.engine.generate_stream(
                        text, voice_ref, speed=speed, normalize=False
                    ):
                        if not self._is_generation_valid(gen_id):
                            break
                        if not self.player.enqueue(sample_rate, audio_chunk, gen_id):
                            break
                except Exception as exc:
                    if self._is_generation_valid(gen_id):
                        print(f"[Dhatri Speak] Error during generation/playback: {exc}")
                finally:
                    with self._state_lock:
                        self._synthesizing = False
                    self._refresh_speaking_state()

            except queue.Empty:
                continue
            except Exception as exc:
                print(f"[Dhatri Speak] Error during playback loop: {exc}")

        self.player.stop()

    def stop(self) -> None:
        with self._state_lock:
            self._run_flag = False
        self.interrupt()
        self.text_queue.put(None)
        self.wait(5000)
