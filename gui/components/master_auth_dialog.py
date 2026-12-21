"""CyberLife FUI masked Owner Password dialog for Master Identity unlock & room override."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from gui.styles import (
    COLOR_BG,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    FONT_DISPLAY,
    FONT_MONO,
)


class OwnerPasswordDialog(QDialog):
    """Masked modal prompting Hardik for the Owner Password without leaking it on screen."""

    def __init__(
        self,
        parent=None,
        *,
        reason: str = "Confidential access requires verification.",
        others_present: bool = False,
        room_override_ttl_sec: int = 120,
        unlock_ttl_sec: int = 300,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Owner Verification")
        self.setModal(True)
        self.setMinimumWidth(420)
        self._password_value = ""
        self._keep_unlocked = False

        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {COLOR_BG};
                border: 1px solid rgba(56, 189, 248, 0.40);
                border-radius: 2px;
            }}
            QLabel {{
                color: {COLOR_TEXT_PRIMARY};
                font-size: 13px;
            }}
            QLineEdit {{
                background-color: {COLOR_SURFACE};
                color: {COLOR_TEXT_PRIMARY};
                border: 1px solid rgba(56, 189, 248, 0.35);
                border-radius: 2px;
                padding: 8px 10px;
                font-family: {FONT_MONO};
                font-size: 13px;
            }}
            QCheckBox {{
                color: {COLOR_TEXT_PRIMARY};
                font-size: 12px;
                spacing: 8px;
            }}
            """
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        hdr = QLabel("OWNER VERIFICATION REQUIRED")
        hdr.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 14px; font-weight: 700; "
            f"letter-spacing: 2px; color: {COLOR_SECONDARY if others_present else COLOR_PRIMARY};"
        )
        lay.addWidget(hdr)

        reason_lbl = QLabel(reason)
        reason_lbl.setWordWrap(True)
        reason_lbl.setStyleSheet(f"color: {COLOR_TEXT_MUTED}; font-size: 12px;")
        lay.addWidget(reason_lbl)

        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_edit.setPlaceholderText("Enter owner password (hidden)")
        self.password_edit.returnPressed.connect(self._on_submit)
        lay.addWidget(self.password_edit)

        self.keep_unlocked_check = None
        if others_present:
            mins_label = (
                f"{room_override_ttl_sec // 60} min"
                if room_override_ttl_sec >= 120
                else f"{room_override_ttl_sec}s"
            )
            self.keep_unlocked_check = QCheckBox(
                f"Allow follow-ups for {mins_label} (even with others present)"
            )
            self.keep_unlocked_check.setChecked(False)
            lay.addWidget(self.keep_unlocked_check)

            note_lbl = QLabel(
                "Unchecked = this request only, then immediately re-locks."
            )
            note_lbl.setStyleSheet(f"color: {COLOR_TEXT_MUTED}; font-size: 11px;")
            lay.addWidget(note_lbl)
        else:
            mins_label = (
                f"{unlock_ttl_sec // 60} min"
                if unlock_ttl_sec >= 120
                else f"{unlock_ttl_sec}s"
            )
            note_lbl = QLabel(
                f"Unlocks for {mins_label} (auto-locks immediately if someone else enters frame)."
            )
            note_lbl.setStyleSheet(f"color: {COLOR_TEXT_MUTED}; font-size: 11px;")
            lay.addWidget(note_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        cancel_btn = QPushButton("CANCEL")
        cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 255, 255, 0.05); color: {COLOR_TEXT_MUTED}; "
            f"border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 2px; "
            f"padding: 7px 14px; font-family: {FONT_MONO}; font-size: 11px; }}"
        )
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        unlock_btn = QPushButton("UNLOCK & CONTINUE")
        unlock_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        unlock_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_BG}; border: none; "
            f"border-radius: 2px; padding: 7px 16px; font-family: {FONT_MONO}; "
            f"font-size: 11px; font-weight: 700; }}"
        )
        unlock_btn.clicked.connect(self._on_submit)
        btn_row.addWidget(unlock_btn)
        lay.addLayout(btn_row)

        self.password_edit.setFocus()

    def _on_submit(self) -> None:
        self._password_value = self.password_edit.text()
        self._keep_unlocked = bool(
            self.keep_unlocked_check.isChecked() if self.keep_unlocked_check is not None else False
        )
        self.password_edit.clear()
        self.accept()

    def reject(self) -> None:
        self._password_value = ""
        self._keep_unlocked = False
        self.password_edit.clear()
        super().reject()

    def get_result(self) -> tuple[str, bool]:
        """Return `(password, keep_unlocked)` and clear stored buffer."""
        val = (self._password_value, self._keep_unlocked)
        self._password_value = ""
        return val
