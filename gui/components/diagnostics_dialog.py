import sys
import os
import ctypes
import torch
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QGridLayout
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from config_manager import config

def get_system_ram_info():
    """Query Windows memory status using native Win32 API via ctypes."""
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('sullAvailExtendedVirtual', ctypes.c_ulonglong)
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            used_mb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024 * 1024)
            total_mb = stat.ullTotalPhys / (1024 * 1024)
            return f"{used_mb:.0f} MB / {total_mb:.0f} MB ({stat.dwMemoryLoad}% load)"
    except Exception:
        pass
    return "Available (OS managed)"

class DiagnosticsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dhatri — System Architecture & Diagnostics")
        self.resize(640, 600)
        self.setMinimumSize(580, 560)
        self.setStyleSheet("""
            QDialog {
                background-color: #0e121e;
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 16px;
            }
            QLabel {
                color: #e2e8f0;
                font-family: 'Segoe UI', 'Inter', sans-serif;
            }
            QFrame#card {
                background-color: #151c2c;
                border: 1px solid rgba(255, 255, 255, 0.07);
                border-radius: 12px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        # Header
        header = QHBoxLayout()
        icon = QLabel("⚡")
        icon.setStyleSheet("font-size: 24px;")
        header.addWidget(icon)
        
        title_box = QVBoxLayout()
        title = QLabel("System Architecture & Status")
        title.setStyleSheet("font-size: 17px; font-weight: 800; color: #ffffff;")
        subtitle = QLabel("Multi-Modal Offline Edge Microservices Mesh")
        subtitle.setStyleSheet("font-size: 12px; color: #818cf8;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        layout.addLayout(header)

        # Diagnostics Grid Card
        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(16, 16, 16, 16)
        grid.setSpacing(10)

        # Hardware check
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU Mode (Active)"
        cuda_badge = "🟢 ONLINE (CUDA)" if cuda_avail else "🟡 CPU Fallback"

        vram_info = "N/A (CPU Mode)"
        if cuda_avail:
            try:
                alloc_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
                total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
                vram_info = f"{alloc_mb:.0f} MB / {total_mb:.0f} MB"
            except Exception:
                vram_info = "CUDA Enabled"

        ram_info = get_system_ram_info()
        cam_idx = config.get("vision", "camera_index", 0)
        skip = config.get("vision", "inference_frame_skip", 4)
        yolo_cfg = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        vision_desc = f"{yolo_cfg} + ArcFace (Cam: {cam_idx}, Skip: {skip})"
        vision_badge = "🟢 Ready"
        try:
            vms = sys.modules.get("vision_microservice.main_vision_service")
            if vms is not None:
                v_diag = vms.get_vision_diagnostics()
                v_status = str(v_diag.get("status", "stopped")).upper()
                res_wh = v_diag.get("camera_resolution", (0, 0))
                if v_status == "ONLINE":
                    ov_suffix = (
                        f", Open-Vocab {v_diag.get('open_vocab_count', 0)}"
                        if v_diag.get("open_vocab")
                        else ""
                    )
                    vision_desc = (
                        f"{v_diag.get('yolo_model', yolo_cfg)} + ArcFace-R50 "
                        f"({res_wh[0]}x{res_wh[1]}, {v_diag.get('inference_ms', 0):.0f}ms{ov_suffix})"
                    )
                    vision_badge = "🟢 Active"
                elif v_status in ("CAMERA_ERROR", "MODEL_ERROR"):
                    vision_badge = "🔴 Error"
                elif v_status == "RECOVERING":
                    vision_badge = "🟡 Recovering"
        except Exception:
            pass
        voice = config.get("voice", "default_voice", "default_voice.wav")
        ww_thresh = config.get("audio", "wake_word_threshold", 0.3)
        silence_thresh = config.get("audio", "silence_threshold", 1.4)
        listen_diag = {}
        if parent is not None and getattr(parent, "listen_thread", None):
            listen_diag = getattr(parent.listen_thread, "latest_diagnostics", {}) or {}

        active_mic = listen_diag.get("active_device_name") or (
            config.get("audio", "input_device_name") or "Auto Hardware Mic"
        )
        noise_rms = listen_diag.get("ambient_noise_floor_rms")
        eff_thresh = listen_diag.get("effective_wake_threshold", ww_thresh)
        stt_status = listen_diag.get("whisper_status", "Unknown")
        triggers = listen_diag.get("wake_word_triggers", 0)
        false_triggers = listen_diag.get("false_triggers", 0)

        listen_desc = (
            f"Mic: {active_mic} | Thresh: {eff_thresh:.2f}, Stop: {silence_thresh:.1f}s"
        )
        if noise_rms is not None:
            listen_desc += (
                f"\nAmbient RMS: {noise_rms:.0f} | Triggers: {triggers} "
                f"(False: {false_triggers}) | STT: {stt_status}"
            )
        listen_badge = "🟢 Armed"
        if parent is not None:
            cur_state = getattr(parent, "current_listen_state", "WAKEWORD").upper()
            if cur_state == "RECOVERING":
                listen_badge = "🟡 Recovering"
            elif cur_state == "MIC_ERROR":
                listen_badge = "🔴 Mic Error"
            elif cur_state == "STANDBY":
                listen_badge = "⚪ Standby"

        brain_desc = f"Ollama ({config.get('brain', 'model', 'auto')})"
        brain_badge = "⚪ Standby"
        mem_desc = "ChromaDB + Profile"
        mem_badge = "🟢 Active" if config.get("brain", "memory_enabled", True) else "⚪ Off"
        if parent is not None and getattr(parent, "brain_thread", None):
            try:
                b_diag = parent.brain_thread.get_diagnostics()
                b_avail = bool(b_diag.get("ollama_available"))
                b_model = b_diag.get("model", "auto")
                b_prof = b_diag.get("resource_profile", "auto")
                b_vram = b_diag.get("ollama_vram_mb", 0.0)
                b_ram = b_diag.get("ollama_ram_mb", 0.0)
                if b_avail:
                    vram_part = f" | VRAM {b_vram:.0f}MB" if b_vram else ""
                    spill_part = f" | RAM {b_ram:.0f}MB" if b_ram else ""
                    brain_desc = f"{b_model} ({b_prof}){vram_part}{spill_part}"
                    brain_badge = "🟢 Connected"
                else:
                    brain_desc = f"{b_model} — Ollama Offline"
                    brain_badge = "🟡 Offline"
                m_stats = b_diag.get("memory_stats", {}) or {}
                epi_cnt = m_stats.get("episodic_memory_count", 0)
                win_cnt = m_stats.get("conversation_window_size", 0)
                rules_cnt = b_diag.get("learnings_count", 0)
                mem_desc = f"Window: {win_cnt} msgs | Episodic: {epi_cnt} | Rules: {rules_cnt}"
                if not m_stats.get("chromadb_available", False):
                    mem_badge = "🟡 Window Only"
            except Exception:
                pass

        offline_flag = config.get("brain", "offline_mode", False)
        sec_desc = (
            "100% offline edge execution (Web tools disabled)"
            if offline_flag
            else "Local edge AI • Wikipedia web grounding on demand"
        )

        metrics = [
            ("⚡ GPU Accelerator", gpu_name, cuda_badge),
            ("💾 GPU VRAM Usage", vram_info, "🟢 GPU" if cuda_avail else "🟡 CPU"),
            ("🧠 System Memory (RAM)", ram_info, "🟢 Active"),
            ("🧩 Brain Microservice", brain_desc, brain_badge),
            ("📚 Brain Memory", mem_desc, mem_badge),
            ("🎙️ Listen Microservice", listen_desc, listen_badge),
            ("🔊 Speak Microservice", f"MeloTTS + OpenVoice ({os.path.basename(voice)})", "🟢 Ready"),
            ("👁️ Vision Microservice", vision_desc, vision_badge),
            ("🔒 Security & Network", sec_desc, "🟢 Secure")
        ]

        for row, (name, desc, status) in enumerate(metrics):
            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("font-weight: 700; font-size: 12px; color: #ffffff;")
            grid.addWidget(name_lbl, row, 0)

            desc_lbl = QLabel(desc)
            desc_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
            grid.addWidget(desc_lbl, row, 1)

            status_lbl = QLabel(status)
            status_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #38bdf8;")
            status_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(status_lbl, row, 2)

        layout.addWidget(card)

        # Close button
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        close_btn = QPushButton("Done")
        close_btn.setFixedSize(90, 36)
        close_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        close_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6366f1, stop:1 #8b5cf6);
                color: #ffffff;
                font-weight: bold;
                border-radius: 8px;
                border: none;
            }
            QPushButton:hover {
                background: #4f46e5;
            }
        """)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)
