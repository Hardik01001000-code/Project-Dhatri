from PyQt6.QtCore import QThread, pyqtSignal
import queue
import threading
import os
from config_manager import config
from speak_microservice.text_normalizer import normalize_for_speech


class SpeakThread(QThread):
    # Signals for the GUI to react to speaking state changes
    speaking_started = pyqtSignal()
    speaking_finished = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.text_queue = queue.Queue()
        self.audio_queue = None
        self._run_flag = True
        self._interrupted = False
        self.is_speaking = False
        self.engine = None
        self._sd = None
        self._tts_cls = None
        self._load_failed = False

        # Load voice settings from config
        configured_voice = config.get("voice", "default_voice", "default_voice.wav")
        speak_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "speak_microservice",
        )
        self.default_voice_path = (
            os.path.join(speak_dir, configured_voice)
            if not os.path.isabs(configured_voice)
            else configured_voice
        )
        self.is_muted = config.get("voice", "is_muted", False)

    def reset_interrupt(self):
        """Clear interrupt flag cleanly at the start of a new user turn."""
        self._interrupted = False

    def speak(self, text: str):
        """Clean and queue text for speech synthesis."""
        if not self.is_muted and not self._interrupted:
            cleaned = normalize_for_speech(text)
            if cleaned:
                self.text_queue.put(cleaned)

    def interrupt(self):
        """Immediately cut off audio playback and flush pending speeches."""
        self._interrupted = True

        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass

        while not self.text_queue.empty():
            try:
                self.text_queue.get_nowait()
            except queue.Empty:
                break

        if self.audio_queue is not None:
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                    self.audio_queue.task_done()
                except (queue.Empty, ValueError):
                    break

        if self.is_speaking:
            self.is_speaking = False
            self.speaking_finished.emit()

    def set_muted(self, muted: bool):
        self.is_muted = muted
        config.set("voice", "is_muted", muted)
        if muted:
            self.interrupt()
        else:
            self._interrupted = False

    def set_voice(self, voice_path: str):
        """Change the reference cloned voice."""
        if os.path.exists(voice_path):
            self.default_voice_path = voice_path
            config.set("voice", "default_voice", os.path.basename(voice_path))
            if self.engine:
                try:
                    self.engine.get_target_speaker_embedding(voice_path)
                except Exception as e:
                    print(f"[Dhatri Speak] Warning pre-warming voice: {e}")

    def _audio_player_worker(self, audio_queue, sd):
        """Background worker that plays audio chunks from the queue."""
        while True:
            item = audio_queue.get()
            if item is None:
                audio_queue.task_done()
                break

            sample_rate, chunk = item
            if not self._interrupted and not self.is_muted:
                try:
                    sd.play(chunk, sample_rate)
                    sd.wait()
                except Exception as e:
                    if not self._interrupted:
                        print(f"[Dhatri Speak] Playback error in worker: {e}")
            audio_queue.task_done()

    def _ensure_engine_loaded(self) -> bool:
        """Lazily load TTSEngine on demand (saves ~800-1000 MB VRAM when started muted)."""
        if self.engine is not None:
            return True
        if self._load_failed or self._tts_cls is None:
            return False

        if not os.path.exists(self.default_voice_path):
            fallback_voice = os.path.join(
                os.path.dirname(self.default_voice_path), "test_reference.wav"
            )
            if os.path.exists(fallback_voice):
                import shutil

                print(f"[Dhatri Speak] Setting default voice from {fallback_voice}")
                shutil.copyfile(fallback_voice, self.default_voice_path)
            else:
                print(
                    f"[Dhatri Speak] ERROR: default_voice.wav not found at {self.default_voice_path}"
                )
                self._load_failed = True
                return False

        print("[Dhatri Speak] Initializing TTS Engine...")
        try:
            self.engine = self._tts_cls(preload_voice=self.default_voice_path)
            print("[Dhatri Speak] TTS Engine ready!")
            return True
        except Exception as e:
            print(f"[Dhatri Speak] Error starting TTS Engine: {e}")
            self._load_failed = True
            return False

    def run(self):
        try:
            from speak_microservice.tts_engine import TTSEngine
            import sounddevice as sd

            self._tts_cls = TTSEngine
            self._sd = sd
        except ImportError as e:
            print(f"[Dhatri Speak] Error importing TTS engine or sounddevice: {e}")
            return

        output_dev = config.get("audio", "output_device_index")
        if output_dev is not None:
            try:
                curr_in, _ = sd.default.device
                sd.default.device = (curr_in, int(output_dev))
                print(f"[Dhatri Speak] Using custom output device index: {output_dev}")
            except Exception as e:
                print(f"[Dhatri Speak] Warning setting output device: {e}")

        lazy_muted = bool(config.get("brain", "lazy_load_tts_when_muted", True))
        if self.is_muted and lazy_muted:
            print("[Dhatri Speak] Voice is muted — deferring TTS VRAM load until unmuted.")
        else:
            self._ensure_engine_loaded()

        self.audio_queue = queue.Queue(maxsize=4)
        player_thread = threading.Thread(
            target=self._audio_player_worker, args=(self.audio_queue, sd), daemon=True
        )
        player_thread.start()

        while self._run_flag:
            try:
                # If unmuted later after deferred startup, warm up TTS while idle
                if (
                    not self.is_muted
                    and self.engine is None
                    and not self._load_failed
                ):
                    self._ensure_engine_loaded()

                text = self.text_queue.get(timeout=0.1)
                if text is None:
                    break

                if not text or not str(text).strip() or self.is_muted or self._interrupted:
                    continue

                if not self._ensure_engine_loaded():
                    continue

                self._interrupted = False
                self.is_speaking = True
                self.speaking_started.emit()

                try:
                    speed = config.get("voice", "speed", 1.0)
                    for sample_rate, audio_chunk in self.engine.generate_stream(
                        text, self.default_voice_path, speed=speed
                    ):
                        if not self._run_flag or self.is_muted or self._interrupted:
                            break
                        self.audio_queue.put((sample_rate, audio_chunk))

                    if not self._interrupted:
                        self.audio_queue.join()
                except Exception as e:
                    if not self._interrupted:
                        print(f"[Dhatri Speak] Error during generation/playback: {e}")
                finally:
                    if self.is_speaking:
                        self.is_speaking = False
                        self.speaking_finished.emit()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Dhatri Speak] Error during playback loop: {e}")

        if self.audio_queue:
            try:
                self.audio_queue.put(None, timeout=2)
            except queue.Full:
                pass
            player_thread.join(timeout=3)

    def stop(self):
        self._run_flag = False
        self.interrupt()
        self.text_queue.put(None)
        self.wait(5000)
