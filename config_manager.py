import os
import json
import threading
from typing import Any, Dict

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

DEFAULT_CONFIG: Dict[str, Any] = {
    "audio": {
        "input_device_index": None,
        "input_device_name": None,
        "input_device_host_api": None,
        "output_device_index": None,
        "output_device_name": None,
        "output_device_host_api": None,
        "wake_word_threshold": 0.3,
        "silence_threshold": 1.4,
        "min_speech_rms": 120.0,
        "enable_dc_blocker": True,
        "disable_wakeword_agc": True,
        "wake_word_model": "dhatri.onnx",
        "wake_word_verifier_path": None,
        "wake_word_vad_threshold": 0.25,
        "wake_word_patience": 2,
        "wake_word_cooldown_sec": 1.5,
        "phantom_trigger_auto_raise": True,
        "barge_in_enabled": False,
        "follow_up_window_sec": 4.5,
        "max_stream_reconnect_attempts": 10,
        "transcription_timeout_sec": 10.0,
        "stt_profile": "auto",
        "stt_languages": ["en", "te"],
        "stt_device": "auto",
        "stt_compute_type": "int8",
        "stt_vram_min_turbo_mb": 1900,
        "stt_vram_min_small_mb": 850,
        "stt_multilingual_per_segment": True,
        "stt_without_timestamps": True,
        "stt_slang_hotwords_enabled": True,
        "stt_custom_hotwords": [],
        "adaptive_noise_floor": True,
        "noise_floor_window_chunks": 100,
        "worker_max_restarts": 3,
        "worker_restart_window_sec": 60
    },
    "voice": {
        "default_voice": "default_voice.wav",
        "base_speaker": "EN-US",
        "clone_mode": "auto",
        "speed": 1.0,
        "sdp_ratio": 0.45,
        "noise_scale": 0.65,
        "noise_scale_w": 0.85,
        "vc_tau": 0.55,
        "is_muted": False
    },
    "vision": {
        "camera_index": 0,
        "camera_backend": "auto",
        "capture_width": 1280,
        "capture_height": 720,
        "display_width": 1280,
        "display_height": 720,
        "target_fps": 30,
        "mirror_feed": True,
        "fit_mode": "contain",
        "display_enhance": "none",
        "overlay_style": "hud",
        "inference_frame_skip": 4,
        "adaptive_frame_skip": True,
        "yolo_model": "yoloe-26m-seg.pt",
        "yolo_conf_threshold": 0.45,
        "yolo_imgsz": 640,
        "open_vocab_classes": [],
        "face_model": "auto",
        "secondary_face_model": "auto",
        "face_det_model": "det_10g.onnx",
        "face_execution_provider": "auto",
        "face_enable_fiqa": True,
        "face_enable_headpose": True,
        "face_enable_liveness": True,
        "face_liveness_threshold": 0.50,
        "face_live_flip_tta": False,
        "face_similarity_threshold": None,
        "face_match_tolerance": 0.6,
        "api_host": "127.0.0.1",
        "api_port": 8000
    },
    "brain": {
        "model": "auto",
        "preferred_model": "qwen2.5:3b",
        "fallback_model": "qwen3:1.7b",
        "ollama_url": "http://127.0.0.1:11434",
        "resource_profile": "auto",
        "num_ctx": 2048,
        "keep_alive": "2m",
        "thinking_mode": "auto",
        "max_conversation_turns": 10,
        "memory_enabled": True,
        "memory_top_k": 3,
        "offline_mode": False,
        "allow_vision_vlm": False,
        "vision_vlm_model": "moondream",
        "lazy_load_tts_when_muted": True,
        "master_guard_enabled": True,
        "master_name": "Hardik",
        "master_face_label": "Hardik",
        "master_password_hash": "",
        "master_unlock_ttl_seconds": 300,
        "master_room_override_ttl_seconds": 120,
        "master_block_multi_person": True,
        "master_min_face_similarity": 0.0
    },
    "general": {
        "auto_send": True,
        "minimize_to_tray": False,
        "start_minimized": False
    }
}

class ConfigManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance._lock_instance = threading.Lock()
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        self.config = json.loads(json.dumps(DEFAULT_CONFIG))
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    user_data = json.load(f)
                    # Deep merge with defaults so newly added keys are always present
                    for section, values in user_data.items():
                        if section in self.config and isinstance(values, dict):
                            self.config[section].update(values)
                        else:
                            self.config[section] = values
            except Exception as e:
                print(f"[ConfigManager] Warning: Could not read {CONFIG_FILE}: {e}")
        else:
            self.save()

    def get(self, section: str, key: str, default: Any = None) -> Any:
        with self._lock_instance:
            try:
                return self.config[section][key]
            except (KeyError, TypeError):
                return default

    def set(self, section: str, key: str, value: Any):
        with self._lock_instance:
            if section not in self.config:
                self.config[section] = {}
            self.config[section][key] = value
            self.save()

    def update_section(self, section: str, values: Dict[str, Any]):
        with self._lock_instance:
            if section not in self.config:
                self.config[section] = {}
            self.config[section].update(values)
            self.save()

    def save(self):
        try:
            tmp_file = CONFIG_FILE + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_file, CONFIG_FILE)
        except Exception as e:
            print(f"[ConfigManager] Error saving {CONFIG_FILE}: {e}")

# Global singleton
config = ConfigManager()
