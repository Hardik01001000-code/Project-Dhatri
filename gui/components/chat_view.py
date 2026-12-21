"""CyberLife FUI Dialogue Stream (Screen 2 Left Column).

Fixes unscoped QFrame stylesheet cascades so borders/padding never leak onto
child QLabels, enforces PlainText rendering on code/user blocks, and uses
current Split-Brain SQLite FTS5 + sqlite-vec terminology.
"""

from __future__ import annotations

import datetime
import html
import re

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui.components.fui_widgets import HudGlassFrame
from gui.styles import (
    COLOR_BG,
    COLOR_PRIMARY,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_BODY,
    FONT_DISPLAY,
    FONT_MONO,
)


class CodeCardWidget(QFrame):
    """Dark FUI syntax-formatted code block with 1-click copy action."""

    def __init__(self, code_text: str, language: str = "CODE", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("codeCard")
        self.code_text = code_text.strip()
        self.setStyleSheet(
            f"QFrame#codeCard {{ background-color: {COLOR_BG}; "
            f"border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 2px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 2)
        lang_badge = QLabel(f"{language.upper() if language else 'CODE'} // SNIPPET")
        lang_badge.setStyleSheet(
            f"color: {COLOR_TEXT_MUTED}; font-family: {FONT_MONO}; "
            f"font-size: 10px; font-weight: 600; letter-spacing: 1.2px; border: none;"
        )
        hdr.addWidget(lang_badge)
        hdr.addStretch(1)

        copy_btn = QPushButton("COPY")
        copy_btn.setFixedSize(56, 22)
        copy_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        copy_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {COLOR_PRIMARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 2px; "
            f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; padding: 0px; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.12); "
            f"border-color: {COLOR_PRIMARY}; }}"
        )
        copy_btn.clicked.connect(lambda: self._copy(copy_btn))
        hdr.addWidget(copy_btn)
        layout.addLayout(hdr)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        layout.addWidget(divider)

        code_lbl = QLabel()
        code_lbl.setTextFormat(Qt.TextFormat.PlainText)
        code_lbl.setWordWrap(True)
        code_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        code_lbl.setText(self.code_text)
        code_lbl.setStyleSheet(
            f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; "
            f"font-size: 11px; padding-top: 2px; border: none;"
        )
        layout.addWidget(code_lbl)

    def _copy(self, btn: QPushButton) -> None:
        QApplication.clipboard().setText(self.code_text)
        btn.setText("COPIED")
        QTimer.singleShot(1400, btn, lambda b=btn: b.setText("COPY"))


class UserMessageWidget(QWidget):
    """Tactical glass card representing a user message."""

    def __init__(self, text: str, timestamp: str | None = None, sender: str = "USER", parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 4)

        card = QFrame()
        card.setObjectName("userCard")
        card.setStyleSheet(
            "QFrame#userCard { background-color: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; }"
        )
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(6)

        hdr = QHBoxLayout()
        sender_lbl = QLabel(sender.upper())
        sender_lbl.setTextFormat(Qt.TextFormat.PlainText)
        sender_lbl.setStyleSheet(
            f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_MONO}; "
            f"font-size: 10px; font-weight: 600; letter-spacing: 1.4px; border: none;"
        )
        hdr.addWidget(sender_lbl)
        hdr.addStretch(1)

        time_str = timestamp or datetime.datetime.now().strftime("%H:%M:%S")
        meta_lbl = QLabel(time_str)
        meta_lbl.setStyleSheet(
            f"color: {COLOR_TEXT_MUTED}; font-family: {FONT_MONO}; font-size: 10px; "
            f"letter-spacing: 1px; border: none;"
        )
        hdr.addWidget(meta_lbl)
        c_lay.addLayout(hdr)

        text_lbl = QLabel(text)
        text_lbl.setTextFormat(Qt.TextFormat.PlainText)
        text_lbl.setWordWrap(True)
        text_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        text_lbl.setStyleSheet(
            f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_BODY}; font-size: 13px; border: none;"
        )
        c_lay.addWidget(text_lbl)

        layout.addWidget(card)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)


class AiMessageWidget(QWidget):
    """Dhatri response card with signature cyan 2px left-border accent."""

    def __init__(self, text: str = "", timestamp: str | None = None, streaming: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._raw_text = text or ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 4)

        bubble_container = QFrame()
        bubble_container.setObjectName("aiBubble")
        bubble_container.setStyleSheet(
            f"QFrame#aiBubble {{ background-color: rgba(7, 9, 13, 0.72); "
            f"border: 1px solid rgba(255, 255, 255, 0.06); "
            f"border-left: 2px solid {COLOR_PRIMARY}; border-radius: 2px; }}"
        )
        self.bubble_layout = QVBoxLayout(bubble_container)
        self.bubble_layout.setContentsMargins(14, 11, 14, 11)
        self.bubble_layout.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)

        name_label = QLabel("DHATRI")
        name_label.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-family: {FONT_MONO}; font-size: 10px; "
            f"font-weight: 700; letter-spacing: 1.6px; border: none;"
        )
        hdr.addWidget(name_label)

        time_str = timestamp or datetime.datetime.now().strftime("%H:%M:%S")
        meta_label = QLabel(time_str)
        meta_label.setStyleSheet(
            f"color: {COLOR_TEXT_MUTED}; font-family: {FONT_MONO}; font-size: 10px; "
            f"letter-spacing: 1px; border: none;"
        )
        hdr.addWidget(meta_label)
        hdr.addStretch(1)

        copy_btn = QPushButton("COPY")
        copy_btn.setFixedSize(50, 20)
        copy_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        copy_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {COLOR_TEXT_MUTED}; "
            f"border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; "
            f"font-family: {FONT_MONO}; font-size: 9px; padding: 0px; }}"
            f"QPushButton:hover {{ color: {COLOR_PRIMARY}; border-color: {COLOR_PRIMARY}; }}"
        )
        copy_btn.clicked.connect(lambda: self._copy_to_clipboard(self._raw_text, copy_btn))
        hdr.addWidget(copy_btn)
        self.bubble_layout.addLayout(hdr)

        self._stream_label = None
        if streaming:
            self._stream_label = QLabel()
            self._stream_label.setTextFormat(Qt.TextFormat.RichText)
            self._stream_label.setWordWrap(True)
            self._stream_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._stream_label.setStyleSheet(
                f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_BODY}; font-size: 13px; border: none;"
            )
            self._stream_label.setText(html.escape(self._raw_text).replace("\n", "<br>"))
            self.bubble_layout.addWidget(self._stream_label)
        else:
            self._render_content(self.bubble_layout, self._raw_text)

        layout.addWidget(bubble_container)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def update_streaming_text(self, text: str) -> None:
        self._raw_text = text
        if self._stream_label is not None:
            self._stream_label.setText(html.escape(text).replace("\n", "<br>"))

    def finalize_content(self, text: str) -> None:
        self._raw_text = text
        if self._stream_label is not None:
            self.bubble_layout.removeWidget(self._stream_label)
            self._stream_label.deleteLater()
            self._stream_label = None
        self._render_content(self.bubble_layout, text)

    def _render_content(self, bubble_layout: QVBoxLayout, text: str) -> None:
        pattern = re.compile(r"```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```")
        last_idx = 0
        matches = list(pattern.finditer(text))

        if not matches:
            lbl = QLabel()
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setStyleSheet("border: none;")
            lbl.setText(self._format_markdown_prose(text))
            bubble_layout.addWidget(lbl)
            return

        for match in matches:
            start, end = match.span()
            prose = text[last_idx:start]
            if prose.strip():
                lbl = QLabel()
                lbl.setTextFormat(Qt.TextFormat.RichText)
                lbl.setWordWrap(True)
                lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lbl.setStyleSheet("border: none;")
                lbl.setText(self._format_markdown_prose(prose))
                bubble_layout.addWidget(lbl)

            lang = match.group(1) or "code"
            card = CodeCardWidget(match.group(2), lang)
            bubble_layout.addWidget(card)
            last_idx = end

        remaining = text[last_idx:]
        if remaining.strip():
            lbl = QLabel()
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setStyleSheet("border: none;")
            lbl.setText(self._format_markdown_prose(remaining))
            bubble_layout.addWidget(lbl)

    def _format_markdown_prose(self, text: str) -> str:
        s = html.escape(text)
        s = re.sub(r"\*\*([^*]+)\*\*", rf'<b style="color: {COLOR_TEXT_PRIMARY};">\1</b>', s)
        s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", rf'<i style="color: {COLOR_PRIMARY};">\1</i>', s)
        s = re.sub(
            r"`([^`]+)`",
            rf'<code style="background: rgba(56, 189, 248, 0.12); color: {COLOR_PRIMARY}; '
            rf'padding: 1px 5px; font-family: Cascadia Mono, Consolas, monospace; font-size: 12px;">\1</code>',
            s,
        )
        lines = s.split("\n")
        formatted_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("- ") or stripped.startswith("* "):
                formatted_lines.append(f'<span style="color: {COLOR_PRIMARY};">▪</span> {stripped[2:]}')
            elif re.match(r"^\d+\.\s+", stripped):
                parts = stripped.split(".", 1)
                num = parts[0]
                content = parts[1].strip() if len(parts) > 1 else ""
                formatted_lines.append(f'<b style="color: {COLOR_PRIMARY};">{num}.</b> {content}')
            else:
                formatted_lines.append(line)
        joined = "<br>".join(formatted_lines)
        return (
            f"<div style='color: {COLOR_TEXT_SECONDARY}; font-size: 13px; "
            f"line-height: 150%;'>{joined}</div>"
        )

    def _copy_to_clipboard(self, text: str, btn: QPushButton) -> None:
        QApplication.clipboard().setText(text)
        btn.setText("COPIED")
        QTimer.singleShot(1400, btn, lambda b=btn: b.setText("COPY"))


class SystemNoticeWidget(QWidget):
    """Subtle mono telemetry notice chip inside dialogue stream."""

    def __init__(self, text: str, icon: str = "▪", parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)

        pill = QLabel(f"{icon}  {text}")
        pill.setTextFormat(Qt.TextFormat.PlainText)
        pill.setWordWrap(True)
        pill.setStyleSheet(
            f"background-color: rgba(255, 255, 255, 0.025); color: {COLOR_TEXT_MUTED}; "
            f"border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 2px; "
            f"padding: 4px 10px; font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.4px;"
        )
        layout.addWidget(pill, stretch=1)


class ThinkingWidget(QWidget):
    """Animated cognitive processing indicator."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        dot = QLabel("◈")
        dot.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 13px; border: none;")
        layout.addWidget(dot)

        self.status_label = QLabel("COGNITIVE_CORE // SYNTHESIZING...")
        self.status_label.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-family: {FONT_MONO}; font-size: 11px; "
            f"letter-spacing: 1px; border: none;"
        )
        layout.addWidget(self.status_label)
        layout.addStretch(1)

        self.dots = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(380)

    def _animate(self) -> None:
        self.dots = (self.dots + 1) % 4
        self.status_label.setText("COGNITIVE_CORE // SYNTHESIZING" + "." * self.dots)

    def stop_timer(self) -> None:
        self.timer.stop()


class ChatView(HudGlassFrame):
    """Tall frosted-glass Dialogue Stream column for Screen 2."""

    suggestion_clicked = pyqtSignal(str)
    rescan_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(corner_color=COLOR_PRIMARY, corner_alpha=180, corner_size=9, bg_alpha=145, parent=parent)
        self.setObjectName("chatView")
        self.setMinimumWidth(260)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(9)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 4)
        title = QLabel("DIALOGUE STREAM")
        title.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 13px; font-weight: 600; "
            f"letter-spacing: 2px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(title)
        hdr.addStretch(1)

        self.badge_lbl = QLabel("SQLITE_VEC // FTS5")
        self.badge_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_PRIMARY};"
        )
        hdr.addWidget(self.badge_lbl)
        main_layout.addLayout(hdr)

        top_div = QFrame()
        top_div.setFixedHeight(1)
        top_div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        main_layout.addWidget(top_div)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self.container = QWidget()
        self.container.setStyleSheet("background-color: transparent;")
        self.chat_layout = QVBoxLayout(self.container)
        self.chat_layout.setContentsMargins(2, 6, 4, 6)
        self.chat_layout.setSpacing(8)

        self.empty_hint = QLabel("No messages yet.\nSay 'Dhatri' or enter a directive below.")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setStyleSheet(
            f"color: {COLOR_TEXT_MUTED}; font-family: {FONT_MONO}; font-size: 11px; "
            f"padding: 28px 16px;"
        )
        self.chat_layout.addWidget(self.empty_hint)
        self.chat_layout.addStretch(1)

        self.scroll_area.setWidget(self.container)
        main_layout.addWidget(self.scroll_area, stretch=1)

        bot_div = QFrame()
        bot_div.setFixedHeight(1)
        bot_div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        main_layout.addWidget(bot_div)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 4, 0, 0)
        footer_row.setSpacing(6)

        chip1 = QPushButton("+ MEMORY")
        chip1.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        chip1.setToolTip("Recall stored local facts and recent context")
        chip1.clicked.connect(
            lambda: self.suggestion_clicked.emit("What do you remember about me and our recent context?")
        )
        footer_row.addWidget(chip1)

        chip2 = QPushButton("+ OPTICS")
        chip2.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        chip2.setToolTip("Ask Dhatri to describe what is in the camera frame")
        chip2.clicked.connect(lambda: self.suggestion_clicked.emit("What can you see right now?"))
        footer_row.addWidget(chip2)
        footer_row.addStretch(1)

        for btn in (chip1, chip2):
            btn.setStyleSheet(
                f"QPushButton {{ background: rgba(255, 255, 255, 0.03); "
                f"border: 1px solid rgba(255, 255, 255, 0.08); color: {COLOR_TEXT_SECONDARY}; "
                f"border-radius: 2px; padding: 5px 9px; font-family: {FONT_MONO}; "
                f"font-size: 10px; letter-spacing: 0.8px; }}"
                f"QPushButton:hover {{ color: {COLOR_PRIMARY}; border-color: rgba(56, 189, 248, 0.45); }}"
            )
        main_layout.addLayout(footer_row)

        self.thinking_widget = None
        self.streaming_widget = None
        self._stream_buffer = ""
        self._stream_flush_timer = QTimer(self)
        self._stream_flush_timer.setSingleShot(True)
        self._stream_flush_timer.setInterval(45)
        self._stream_flush_timer.timeout.connect(self._flush_stream_buffer)
        self._scroll_timer_fast = QTimer(self)
        self._scroll_timer_fast.setSingleShot(True)
        self._scroll_timer_fast.setInterval(30)
        self._scroll_timer_fast.timeout.connect(self._do_scroll)
        self._scroll_timer_late = QTimer(self)
        self._scroll_timer_late.setSingleShot(True)
        self._scroll_timer_late.setInterval(110)
        self._scroll_timer_late.timeout.connect(self._do_scroll)
        self.has_messages = False
        self._active_user_label = "USER"

    def _hide_empty_hint(self) -> None:
        if self.empty_hint is not None and not self.empty_hint.isHidden():
            self.empty_hint.hide()

    def set_active_user_label(self, name: str | None) -> None:
        cleaned = (name or "").strip()
        self._active_user_label = cleaned.upper() if cleaned else "USER"

    def append_ai_stream_token(self, token: str) -> None:
        if not token:
            return
        self.has_messages = True
        self._hide_empty_hint()
        self.hide_thinking()

        if self.streaming_widget is None:
            self._stream_buffer = ""
            self.streaming_widget = AiMessageWidget("", streaming=True)
            idx = max(0, self.chat_layout.count() - 1)
            self.chat_layout.insertWidget(idx, self.streaming_widget)

        self._stream_buffer += token
        if not self._stream_flush_timer.isActive():
            self._stream_flush_timer.start()

    def _flush_stream_buffer(self) -> None:
        if self.streaming_widget is not None:
            self.streaming_widget.update_streaming_text(self._stream_buffer)
            sb = self.scroll_area.verticalScrollBar()
            sb.setValue(sb.maximum())

    def finish_ai_stream(self, text: str) -> None:
        self._stream_flush_timer.stop()
        self.hide_thinking()
        self._hide_empty_hint()
        if self.streaming_widget is not None:
            self.streaming_widget.finalize_content(text)
            self.streaming_widget = None
            self._stream_buffer = ""
            self._scroll_to_bottom()
        else:
            self.add_ai_message(text)

    def discard_ai_stream(self) -> None:
        self._stream_flush_timer.stop()
        self._stream_buffer = ""
        if self.streaming_widget is not None:
            self.chat_layout.removeWidget(self.streaming_widget)
            self.streaming_widget.deleteLater()
            self.streaming_widget = None

    def add_user_message(self, text: str) -> None:
        self.has_messages = True
        self._hide_empty_hint()
        w = UserMessageWidget(text, sender=self._active_user_label)
        idx = max(0, self.chat_layout.count() - 1)
        self.chat_layout.insertWidget(idx, w)
        self._scroll_to_bottom()

    def add_ai_message(self, text: str) -> None:
        self.has_messages = True
        self._hide_empty_hint()
        self.hide_thinking()
        w = AiMessageWidget(text)
        idx = max(0, self.chat_layout.count() - 1)
        self.chat_layout.insertWidget(idx, w)
        self._scroll_to_bottom()

    def add_system_notice(self, text: str, icon: str = "▪") -> None:
        self._hide_empty_hint()
        w = SystemNoticeWidget(text, icon)
        idx = max(0, self.chat_layout.count() - 1)
        self.chat_layout.insertWidget(idx, w)
        self._scroll_to_bottom()

    def show_thinking(self) -> None:
        self._hide_empty_hint()
        if self.thinking_widget is None:
            self.thinking_widget = ThinkingWidget()
            idx = max(0, self.chat_layout.count() - 1)
            self.chat_layout.insertWidget(idx, self.thinking_widget)
            self._scroll_to_bottom()

    def hide_thinking(self) -> None:
        if self.thinking_widget is not None:
            self.thinking_widget.stop_timer()
            self.chat_layout.removeWidget(self.thinking_widget)
            self.thinking_widget.hide()
            self.thinking_widget.deleteLater()
            self.thinking_widget = None

    def clear_chat(self) -> None:
        self.stop_timers()
        self.discard_ai_stream()
        self.hide_thinking()
        items_to_remove = []
        for i in range(self.chat_layout.count()):
            item = self.chat_layout.itemAt(i)
            widget = item.widget() if item else None
            if widget is not None and widget is not self.empty_hint:
                items_to_remove.append(widget)
        for widget in items_to_remove:
            self.chat_layout.removeWidget(widget)
            widget.deleteLater()
        if self.empty_hint is not None:
            self.empty_hint.show()
        self.has_messages = False

    def stop_timers(self) -> None:
        """Stop child stream/scroll/thinking timers cleanly on close or clear."""
        self._stream_flush_timer.stop()
        self._scroll_timer_fast.stop()
        self._scroll_timer_late.stop()
        if self.thinking_widget is not None:
            self.thinking_widget.stop_timer()

    def _do_scroll(self) -> None:
        sb = self.scroll_area.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _scroll_to_bottom(self) -> None:
        self._scroll_timer_fast.start()
        self._scroll_timer_late.start()
