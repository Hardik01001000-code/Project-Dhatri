"""GUI Face Enrollment & Identity Manager for SCRFD-10GF + ArcFace-R50."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config_manager import config


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    """Convert a BGR ndarray cleanly into a scaled QPixmap preserving aspect ratio."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        max(1, int(max_w)),
        max(1, int(max_h)),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _load_thumbnail_icon(filepath: str, size: int = 84) -> QIcon:
    """Load an EXIF-corrected square thumbnail QIcon safely on Windows Unicode paths."""
    try:
        with Image.open(filepath) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(img)
        h, w, ch = arr.shape
        qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        return QIcon(QPixmap.fromImage(qimg))
    except Exception:
        return QIcon()


class FaceEnrollmentDialog(QDialog):
    """Modal dialog for live camera capture, photo upload, unknown promotion, and cleanup."""

    faces_updated = pyqtSignal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Face Enrollment & Known People")
        self.resize(900, 640)
        self.setMinimumSize(780, 560)

        self._local_camera: Any = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_inspection: Any = None
        self._tick_counter = 0
        self._enrolled_people: List[Dict[str, Any]] = []
        self._upload_entries: List[Dict[str, Any]] = []

        self._apply_styles()
        self._build_ui()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(80)
        self._preview_timer.timeout.connect(self._on_preview_tick)

        self._refresh_all_data()
        # Automatically mirror feed immediately if live Vision workers are already active
        self._maybe_autostart_preview()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QDialog {
                background-color: #0c0f17;
                color: #e2e8f0;
                font-family: 'Segoe UI', 'Inter', sans-serif;
            }
            QLabel {
                color: #e2e8f0;
                font-size: 13px;
            }
            QFrame#cardBox {
                background-color: #111625;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
            }
            QTabWidget::pane {
                border: 1px solid rgba(255, 255, 255, 0.08);
                background-color: #111625;
                border-radius: 8px;
            }
            QTabBar::tab {
                background: #171d2e;
                color: #94a3b8;
                padding: 7px 14px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-size: 12px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #1e293b;
                color: #38bdf8;
                border-bottom: 2px solid #38bdf8;
            }
            QComboBox {
                background-color: #1a2236;
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 6px;
                padding: 6px 10px;
                font-size: 13px;
            }
            QComboBox QAbstractItemView {
                background-color: #1a2236;
                color: #ffffff;
                selection-background-color: #4f46e5;
            }
            QListWidget {
                background-color: #0d121e;
                color: #e2e8f0;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                padding: 4px;
                font-size: 12px;
            }
            QListWidget::item {
                padding: 5px;
                border-radius: 6px;
            }
            QListWidget::item:selected {
                background-color: rgba(79, 70, 229, 0.38);
                border: 1px solid rgba(129, 140, 248, 0.65);
            }
            QPushButton {
                background-color: #1e293b;
                color: #e2e8f0;
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 7px;
                padding: 7px 13px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #293548;
                color: #ffffff;
            }
            QPushButton:disabled {
                color: #64748b;
                background-color: #131926;
            }
            """
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # Header
        hdr = QVBoxLayout()
        hdr.setSpacing(2)
        title = QLabel("👤 Face Enrollment & Known Identity Manager")
        title.setStyleSheet("font-size: 16px; font-weight: 800; color: #ffffff;")
        hdr.addWidget(title)
        sub = QLabel(
            "Add known people via Live Camera, Photo Upload, or Unknown Captures "
            "(SCRFD-10GF + ArcFace ResNet-50, 0 MB GPU VRAM)."
        )
        sub.setStyleSheet("font-size: 12px; color: #94a3b8;")
        hdr.addWidget(sub)
        root.addLayout(hdr)

        # Split columns
        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self._build_left_enroll_pane(), stretch=3)
        body.addWidget(self._build_right_known_pane(), stretch=2)
        root.addLayout(body, stretch=1)

        # Footer
        footer = QHBoxLayout()
        self.status_banner = QLabel("Ready.")
        self.status_banner.setStyleSheet("color: #94a3b8; font-size: 12px;")
        footer.addWidget(self.status_banner, stretch=1)

        close_btn = QPushButton("Done")
        close_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        close_btn.setStyleSheet(
            "background: #4f46e5; color: #ffffff; padding: 8px 22px; font-weight: 700;"
        )
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_left_enroll_pane(self) -> QWidget:
        card = QFrame()
        card.setObjectName("cardBox")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        # Person Name Input
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_row.addWidget(QLabel("<b>Person Name:</b>"))
        self.name_combo = QComboBox()
        self.name_combo.setEditable(True)
        self.name_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.name_combo.lineEdit() is not None:
            self.name_combo.lineEdit().setPlaceholderText(
                "Type new name (e.g. Alice) or choose existing..."
            )
        name_row.addWidget(self.name_combo, stretch=1)
        vbox.addLayout(name_row)

        self.source_tabs = QTabWidget()
        self.source_tabs.addTab(self._build_camera_tab(), "📸 Live Camera")
        self.source_tabs.addTab(self._build_upload_tab(), "📁 Upload Photos")
        self.source_tabs.addTab(self._build_unknown_tab(), "❓ Unknown Captures")
        self.source_tabs.currentChanged.connect(self._on_tab_changed)
        vbox.addWidget(self.source_tabs, stretch=1)

        return card

    def _build_camera_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        self.cam_preview_label = QLabel("Click 'Start Preview' to open camera")
        self.cam_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_preview_label.setMinimumSize(400, 260)
        self.cam_preview_label.setStyleSheet(
            "background-color: #05070a; border: 1px solid rgba(56, 189, 248, 0.25); "
            "border-radius: 8px; color: #64748b;"
        )
        vbox.addWidget(self.cam_preview_label, stretch=1)

        self.cam_quality_label = QLabel("Camera idle")
        self.cam_quality_label.setStyleSheet(
            "background: rgba(255, 255, 255, 0.04); padding: 6px 10px; "
            "border-radius: 6px; font-size: 12px; color: #94a3b8;"
        )
        vbox.addWidget(self.cam_quality_label)

        btn_row = QHBoxLayout()
        self.preview_btn = QPushButton("▶ Start Preview")
        self.preview_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.preview_btn.clicked.connect(self._toggle_camera_preview)
        btn_row.addWidget(self.preview_btn)

        self.capture_btn = QPushButton("📸 Capture & Enroll Shot")
        self.capture_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.capture_btn.setEnabled(False)
        self.capture_btn.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #10b981, stop:1 #059669); color: #ffffff; font-weight: 700; }"
            "QPushButton:disabled { background: #131926; color: #64748b; }"
        )
        self.capture_btn.clicked.connect(self._capture_and_enroll)
        btn_row.addWidget(self.capture_btn, stretch=1)
        vbox.addLayout(btn_row)

        tip = QLabel(
            "💡 Tip: Capture 2–4 shots (front, slight left, slight right) under normal lighting "
            "for highest ArcFace accuracy."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #64748b; font-size: 11px;")
        vbox.addWidget(tip)
        return tab

    def _build_upload_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        top = QHBoxLayout()
        choose_btn = QPushButton("📂 Select Photo(s)...")
        choose_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        choose_btn.clicked.connect(self._choose_upload_photos)
        top.addWidget(choose_btn)

        clear_btn = QPushButton("Clear Queue")
        clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_btn.clicked.connect(self._clear_upload_queue)
        top.addWidget(clear_btn)
        top.addStretch(1)
        vbox.addLayout(top)

        self.upload_list = QListWidget()
        self.upload_list.setIconSize(QSize(56, 56))
        vbox.addWidget(self.upload_list, stretch=1)

        self.enroll_upload_btn = QPushButton("✓ Enroll Valid Photo(s)")
        self.enroll_upload_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.enroll_upload_btn.setEnabled(False)
        self.enroll_upload_btn.setStyleSheet(
            "QPushButton { background: #4f46e5; color: #ffffff; font-weight: 700; }"
            "QPushButton:disabled { background: #131926; color: #64748b; }"
        )
        self.enroll_upload_btn.clicked.connect(self._enroll_uploaded_photos)
        vbox.addWidget(self.enroll_upload_btn)
        return tab

    def _build_unknown_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)

        top = QHBoxLayout()
        self.unknown_count_lbl = QLabel("<b>Unlabeled Captures (0)</b>")
        top.addWidget(self.unknown_count_lbl)
        top.addStretch(1)

        refresh_btn = QPushButton("🔄 Refresh")
        refresh_btn.clicked.connect(self._refresh_unknown_grid)
        top.addWidget(refresh_btn)

        del_btn = QPushButton("🗑️ Delete Selected")
        del_btn.clicked.connect(self._delete_selected_unknowns)
        top.addWidget(del_btn)
        vbox.addLayout(top)

        self.unknown_grid = QListWidget()
        self.unknown_grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.unknown_grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.unknown_grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.unknown_grid.setIconSize(QSize(88, 88))
        self.unknown_grid.setGridSize(QSize(108, 118))
        self.unknown_grid.setWordWrap(True)
        vbox.addWidget(self.unknown_grid, stretch=1)

        promote_btn = QPushButton("✓ Promote Selected Capture(s) to Person")
        promote_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        promote_btn.setStyleSheet("background: #4f46e5; color: #ffffff; font-weight: 700;")
        promote_btn.clicked.connect(self._promote_selected_unknowns)
        vbox.addWidget(promote_btn)
        return tab

    def _build_right_known_pane(self) -> QWidget:
        card = QFrame()
        card.setObjectName("cardBox")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(8)

        self.known_header_lbl = QLabel("<b>👥 Enrolled People (0)</b>")
        vbox.addWidget(self.known_header_lbl)

        self.people_list = QListWidget()
        self.people_list.setMaximumHeight(175)
        self.people_list.currentRowChanged.connect(self._on_person_selected)
        vbox.addWidget(self.people_list)

        vbox.addWidget(QLabel("<b>Reference Photos:</b>"))
        self.photos_grid = QListWidget()
        self.photos_grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.photos_grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.photos_grid.setIconSize(QSize(72, 72))
        self.photos_grid.setGridSize(QSize(92, 102))
        self.photos_grid.setWordWrap(True)
        vbox.addWidget(self.photos_grid, stretch=1)

        act_row = QHBoxLayout()
        use_name_btn = QPushButton("+ Add Shots")
        use_name_btn.setToolTip("Set selected person in the Name box to add more angles")
        use_name_btn.clicked.connect(self._use_selected_person_name)
        act_row.addWidget(use_name_btn)

        del_photo_btn = QPushButton("Delete Photo")
        del_photo_btn.clicked.connect(self._delete_selected_photo)
        act_row.addWidget(del_photo_btn)

        del_person_btn = QPushButton("Remove Person")
        del_person_btn.setStyleSheet(
            "QPushButton { color: #fca5a5; border-color: rgba(239, 68, 68, 0.35); }"
            "QPushButton:hover { background-color: rgba(239, 68, 68, 0.25); color: #ffffff; }"
        )
        del_person_btn.clicked.connect(self._delete_selected_person)
        act_row.addWidget(del_person_btn)
        vbox.addLayout(act_row)

        return card

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        colors = {"ok": "#34d399", "warn": "#fbbf24", "err": "#f87171", "neutral": "#94a3b8"}
        self.status_banner.setStyleSheet(f"color: {colors.get(tone, '#94a3b8')}; font-size: 12px;")
        self.status_banner.setText(text)

    def _target_person_name(self) -> str:
        return self.name_combo.currentText().strip()

    def _refresh_all_data(self) -> None:
        self._refresh_known_people()
        self._refresh_unknown_grid()

    def _refresh_known_people(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            people = vms.list_enrolled_people()
        except Exception as exc:
            self._set_status(f"Face engine unavailable: {exc}", "err")
            return

        prev_person = (
            self.people_list.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.people_list.currentItem()
            else None
        )
        prev_typed = self._target_person_name()

        self._enrolled_people = people
        total_photos = sum(p["count"] for p in people)
        self.known_header_lbl.setText(
            f"<b>👥 Enrolled People ({len(people)} • {total_photos} photos)</b>"
        )

        self.name_combo.blockSignals(True)
        self.name_combo.clear()
        for entry in people:
            self.name_combo.addItem(entry["name"])
        self.name_combo.setEditText(prev_typed)
        self.name_combo.blockSignals(False)

        self.people_list.blockSignals(True)
        self.people_list.clear()
        restore_row = 0
        for idx, entry in enumerate(people):
            label = (
                f"{entry['name']}  ({entry['count']} photo"
                f"{'s' if entry['count'] != 1 else ''})"
            )
            item = QListWidgetItem(label)
            if entry["files"]:
                item.setIcon(_load_thumbnail_icon(entry["files"][0], size=40))
            item.setData(Qt.ItemDataRole.UserRole, entry["name"])
            self.people_list.addItem(item)
            if prev_person and entry["name"] == prev_person:
                restore_row = idx
        self.people_list.blockSignals(False)

        if people:
            self.people_list.setCurrentRow(restore_row)
            self._on_person_selected(restore_row)
        else:
            self.photos_grid.clear()

        self.faces_updated.emit(len(people), sum(p["templates"] for p in people))

    def _on_person_selected(self, row: int) -> None:
        self.photos_grid.clear()
        if row < 0 or row >= len(self._enrolled_people):
            return
        entry = self._enrolled_people[row]
        for fpath in entry["files"]:
            item = QListWidgetItem(os.path.basename(fpath))
            item.setIcon(_load_thumbnail_icon(fpath, size=72))
            item.setData(Qt.ItemDataRole.UserRole, fpath)
            item.setToolTip(fpath)
            self.photos_grid.addItem(item)

    def _refresh_unknown_grid(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            paths = vms.list_unknown_face_captures(limit=60)
        except Exception:
            paths = []

        self.unknown_grid.clear()
        self.unknown_count_lbl.setText(f"<b>Unlabeled Captures ({len(paths)})</b>")
        for fpath in paths:
            fname = os.path.basename(fpath)
            short_lbl = fname.replace("unknown_", "").rsplit(".", 1)[0][:15]
            item = QListWidgetItem(short_lbl)
            item.setIcon(_load_thumbnail_icon(fpath, size=88))
            item.setData(Qt.ItemDataRole.UserRole, fpath)
            item.setToolTip(fpath)
            self.unknown_grid.addItem(item)

    def _maybe_autostart_preview(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            if vms.is_vision_active():
                self._start_preview()
        except Exception:
            pass

    def _on_tab_changed(self, idx: int) -> None:
        if idx != 0 and self._preview_timer.isActive():
            self._stop_local_camera()

    def _toggle_camera_preview(self) -> None:
        if self._preview_timer.isActive():
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            if not vms.is_vision_active():
                from vision_microservice.camera_manager import CameraManager

                cam_idx = int(config.get("vision", "camera_index", 0))
                cap_w = int(config.get("vision", "capture_width", 1280))
                cap_h = int(config.get("vision", "capture_height", 720))
                self._local_camera = CameraManager(
                    camera_index=cam_idx, target_width=cap_w, target_height=cap_h
                )
                if not self._local_camera.open():
                    self._local_camera = None
                    self._set_status(
                        f"Could not open camera index {cam_idx}.", "err"
                    )
                    return

            self._tick_counter = 0
            self._preview_timer.start()
            self.preview_btn.setText("⏸ Pause Preview")
            self._set_status("Camera preview active.", "ok")
        except Exception as exc:
            self._set_status(f"Failed to start preview: {exc}", "err")

    def _stop_local_camera(self) -> None:
        self._preview_timer.stop()
        if self._local_camera is not None:
            try:
                self._local_camera.close()
            except Exception:
                pass
            self._local_camera = None

    def _stop_preview(self) -> None:
        self._stop_local_camera()
        self.preview_btn.setText("▶ Start Preview")
        self.capture_btn.setEnabled(False)
        self.cam_quality_label.setText("Camera preview paused")

    def _on_preview_tick(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            raw_frame: Optional[np.ndarray] = None
            if vms.is_vision_active():
                self._stop_local_camera_only()
                raw_frame = vms.get_latest_raw_frame()
            elif self._local_camera is not None:
                ok, frame = self._local_camera.read_frame()
                if ok and frame is not None:
                    raw_frame = frame

            if raw_frame is None:
                return

            self._last_raw_frame = raw_frame
            self._tick_counter += 1
            if self._tick_counter % 2 == 1 or self._last_inspection is None:
                self._last_inspection = vms.inspect_face_frame(
                    raw_frame, compute_embedding=False
                )

            preview = raw_frame.copy()
            info = self._last_inspection
            if info is not None and info.best_box is not None:
                x1, y1, x2, y2 = info.best_box
                color = (
                    (0, 220, 120)
                    if info.high_quality
                    else ((0, 190, 255) if info.acceptable else (60, 80, 245))
                )
                cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                self.cam_quality_label.setText(info.status_text)
                q_color = (
                    "#34d399"
                    if info.high_quality
                    else ("#fbbf24" if info.acceptable else "#f87171")
                )
                self.cam_quality_label.setStyleSheet(
                    f"background: rgba(255, 255, 255, 0.05); padding: 6px 10px; "
                    f"border-radius: 6px; font-size: 12px; color: {q_color};"
                )
                self.capture_btn.setEnabled(bool(info.acceptable))
            else:
                self.cam_quality_label.setText(
                    info.status_text if info else "No face detected"
                )
                self.cam_quality_label.setStyleSheet(
                    "background: rgba(255, 255, 255, 0.04); padding: 6px 10px; "
                    "border-radius: 6px; font-size: 12px; color: #f87171;"
                )
                self.capture_btn.setEnabled(False)

            pixmap = _bgr_to_pixmap(
                preview,
                self.cam_preview_label.width(),
                self.cam_preview_label.height(),
            )
            self.cam_preview_label.setPixmap(pixmap)
        except Exception as exc:
            self._set_status(f"Preview error: {exc}", "warn")

    def _stop_local_camera_only(self) -> None:
        if self._local_camera is not None:
            try:
                self._local_camera.close()
            except Exception:
                pass
            self._local_camera = None

    def _capture_and_enroll(self) -> None:
        if self._last_raw_frame is None:
            self._set_status("No camera frame captured yet.", "warn")
            return
        name = self._target_person_name()
        try:
            from vision_microservice import main_vision_service as vms

            res = vms.enroll_face_from_bgr(name, self._last_raw_frame, source_tag="cam")
            self._refresh_known_people()
            self.name_combo.setEditText(name)
            self._set_status(
                f"Enrolled snapshot for '{name}' ({res['people']} people, "
                f"{res['templates']} templates active).",
                "ok",
            )
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Enrollment Notice", str(exc))

    def _choose_upload_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Portrait Photos",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not files:
            return

        try:
            from vision_microservice import main_vision_service as vms
            from vision_microservice.face_engine import _load_image_exif_bgr

            for fpath in files:
                if any(e["path"] == fpath for e in self._upload_entries):
                    continue
                bgr = _load_image_exif_bgr(fpath, max_dim=1280)
                info = vms.inspect_face_frame(bgr, compute_embedding=False)
                valid = info.face_count > 0
                status = (
                    f"✓ Ready (score={info.det_score:.2f})"
                    if valid
                    else "✗ No usable face detected"
                )
                self._upload_entries.append({"path": fpath, "valid": valid})
                item = QListWidgetItem(f"{os.path.basename(fpath)}  —  {status}")
                item.setIcon(_load_thumbnail_icon(fpath, size=56))
                item.setToolTip(fpath)
                self.upload_list.addItem(item)
        except Exception as exc:
            self._set_status(f"Failed inspecting photo: {exc}", "err")

        self.enroll_upload_btn.setEnabled(any(e["valid"] for e in self._upload_entries))

    def _clear_upload_queue(self) -> None:
        self._upload_entries.clear()
        self.upload_list.clear()
        self.enroll_upload_btn.setEnabled(False)

    def _enroll_uploaded_photos(self) -> None:
        name = self._target_person_name()
        valid_paths = [e["path"] for e in self._upload_entries if e["valid"]]
        if not valid_paths:
            self._set_status("No valid face photos in queue.", "warn")
            return
        try:
            from vision_microservice import main_vision_service as vms

            enrolled_count = 0
            errors: List[str] = []
            for fpath in valid_paths:
                try:
                    vms.enroll_face_from_file(name, fpath)
                    enrolled_count += 1
                except Exception as exc:
                    errors.append(f"{os.path.basename(fpath)}: {exc}")

            self._clear_upload_queue()
            self._refresh_known_people()
            self.name_combo.setEditText(name)
            if enrolled_count > 0:
                msg = f"Enrolled {enrolled_count} photo(s) for '{name}'."
                if errors:
                    msg += f" ({len(errors)} skipped)"
                self._set_status(msg, "ok" if not errors else "warn")
            else:
                raise ValueError("; ".join(errors) or "Enrollment failed.")
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Photo Enrollment", str(exc))

    def _selected_unknown_paths(self) -> List[str]:
        return [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.unknown_grid.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole)
        ]

    def _promote_selected_unknowns(self) -> None:
        paths = self._selected_unknown_paths()
        if not paths:
            self._set_status("Select one or more unknown captures first.", "warn")
            return
        name = self._target_person_name()
        try:
            from vision_microservice import main_vision_service as vms

            res = vms.promote_unknown_faces(name, paths)
            promoted = len(res["promoted"])
            failed = len(res["failures"])
            self._refresh_all_data()
            self.name_combo.setEditText(name)
            if promoted > 0:
                self._set_status(
                    f"Promoted {promoted} capture(s) to '{name}'"
                    + (f" ({failed} skipped)." if failed else "."),
                    "ok" if failed == 0 else "warn",
                )
            else:
                msg = res["failures"][0][1] if res["failures"] else "Could not promote selected capture."
                self._set_status(msg, "err")
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Promote Capture", str(exc))

    def _delete_selected_unknowns(self) -> None:
        paths = self._selected_unknown_paths()
        if not paths:
            self._set_status("Select captures to delete first.", "warn")
            return
        reply = QMessageBox.question(
            self,
            "Delete Unknown Captures",
            f"Delete {len(paths)} selected unlabelled capture(s)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            removed = vms.delete_unknown_faces(paths)
            self._refresh_unknown_grid()
            self._set_status(f"Deleted {removed} unlabelled capture(s).", "ok")
        except Exception as exc:
            self._set_status(f"Delete failed: {exc}", "err")

    def _use_selected_person_name(self) -> None:
        item = self.people_list.currentItem()
        if item is not None:
            name = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if name:
                self.name_combo.setEditText(name)
                self._set_status(f"Target person set to '{name}'.", "neutral")

    def _delete_selected_photo(self) -> None:
        p_item = self.people_list.currentItem()
        ph_item = self.photos_grid.currentItem()
        if p_item is None or ph_item is None:
            self._set_status("Select a person and one of their photos first.", "warn")
            return
        person_name = str(p_item.data(Qt.ItemDataRole.UserRole))
        fpath = str(ph_item.data(Qt.ItemDataRole.UserRole))
        reply = QMessageBox.question(
            self,
            "Delete Reference Photo",
            f"Remove '{os.path.basename(fpath)}' from '{person_name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            vms.delete_enrolled_photo(person_name, fpath)
            self._refresh_known_people()
            self._set_status(f"Deleted photo from '{person_name}'.", "ok")
        except Exception as exc:
            self._set_status(str(exc), "err")

    def _delete_selected_person(self) -> None:
        p_item = self.people_list.currentItem()
        if p_item is None:
            self._set_status("Select a person to remove.", "warn")
            return
        person_name = str(p_item.data(Qt.ItemDataRole.UserRole))
        reply = QMessageBox.question(
            self,
            "Remove Enrolled Person",
            f"Remove '{person_name}' and all their enrolled face photos?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            vms.delete_enrolled_person(person_name)
            self._refresh_known_people()
            self._set_status(f"Removed '{person_name}' from known faces.", "ok")
        except Exception as exc:
            self._set_status(str(exc), "err")

    def done(self, result: int) -> None:
        self._stop_preview()
        super().done(result)
