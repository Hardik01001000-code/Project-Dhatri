"""Streaming token filters and sentence chunking for real-time LLM -> TTS pipelining.

Provides:
1. ThinkTagFilter: Character-accurate streaming state machine that strips
   `<think>...</think>` blocks even when tags are split across token chunks.
2. SentenceStreamer: Accumulates visible tokens and yields complete spoken
   sentences on natural punctuation boundaries while keeping fenced code blocks
   (` ```...``` `) intact so TTS speaks a concise notice instead of raw syntax.
"""

from __future__ import annotations

import re

# Sentence-ending punctuation followed by whitespace, avoiding common abbreviations,
# decimals/versions (3.14), and ellipses (...).
_SENTENCE_BOUNDARY = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bProf\.)(?<!\bSr\.)(?<!\bJr\.)"
    r"(?<!\bSt\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\betc\.)(?<!\.\.)"
    r"(?<=[.!?])(?!\.)\s+|(?<=\n)"
)

_MIN_SENTENCE_LENGTH = 12
_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"
_CODE_SPOKEN_NOTICE = "I have displayed the code on screen."


def _longest_tag_prefix(text: str, tag: str) -> int:
    """Return length of the longest suffix of *text* that is a proper prefix of *tag*."""
    max_len = min(len(text), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class ThinkTagFilter:
    """Streaming state machine that separates `<think>...</think>` from visible text."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""
        self._emitted_visible = False

    def feed(self, chunk: str) -> tuple[str, str]:
        """Consume a token chunk and return `(visible_text, thinking_text)`."""
        if not chunk:
            return "", ""

        self._pending += chunk
        visible_parts: list[str] = []
        think_parts: list[str] = []

        while self._pending:
            if not self._in_think:
                idx = self._pending.find(_OPEN_THINK)
                if idx != -1:
                    vis = self._pending[:idx]
                    if vis:
                        visible_parts.append(vis)
                        self._emitted_visible = True
                    self._pending = self._pending[idx + len(_OPEN_THINK) :]
                    self._in_think = True
                    continue

                keep = _longest_tag_prefix(self._pending, _OPEN_THINK)
                emit_len = len(self._pending) - keep
                if emit_len > 0:
                    vis = self._pending[:emit_len]
                    if not self._emitted_visible:
                        vis = vis.lstrip("\r\n")
                    if vis:
                        visible_parts.append(vis)
                        self._emitted_visible = True
                    self._pending = self._pending[emit_len:]
                break

            idx = self._pending.find(_CLOSE_THINK)
            if idx != -1:
                think_parts.append(self._pending[:idx])
                self._pending = self._pending[idx + len(_CLOSE_THINK) :]
                self._in_think = False
                if not self._emitted_visible:
                    self._pending = self._pending.lstrip("\r\n")
                continue

            keep = _longest_tag_prefix(self._pending, _CLOSE_THINK)
            emit_len = len(self._pending) - keep
            if emit_len > 0:
                think_parts.append(self._pending[:emit_len])
                self._pending = self._pending[emit_len:]
            break

        return "".join(visible_parts), "".join(think_parts)

    def flush(self) -> tuple[str, str]:
        """Flush any trailing buffered characters after the stream ends."""
        rem = self._pending
        self._pending = ""
        if not rem:
            return "", ""
        if self._in_think:
            self._in_think = False
            return "", rem
        if not self._emitted_visible:
            rem = rem.lstrip("\r\n")
        if rem:
            self._emitted_visible = True
        return rem, ""

    def reset(self) -> None:
        self._in_think = False
        self._pending = ""
        self._emitted_visible = False


def strip_think_tags(text: str) -> str:
    """Remove all `<think>...</think>` blocks from a complete string."""
    if not text:
        return ""
    flt = ThinkTagFilter()
    vis1, _ = flt.feed(text)
    vis2, _ = flt.flush()
    return (vis1 + vis2).strip()


class SentenceStreamer:
    """Stateful sentence accumulator for low-latency LLM -> TTS pipelining."""

    def __init__(self, min_length: int = _MIN_SENTENCE_LENGTH) -> None:
        self._buffer = ""
        self._min_length = min_length
        self._in_code_block = False
        self._code_notice_emitted = False

    def feed(self, token: str) -> list[str]:
        """Feed a visible token and return complete TTS-ready sentences."""
        if not token:
            return []

        self._buffer += token
        sentences: list[str] = []

        while self._buffer:
            if not self._in_code_block:
                fence_idx = self._buffer.find("```")
                if fence_idx != -1:
                    rest = self._buffer[fence_idx + 3 :]
                    self._buffer = self._buffer[:fence_idx]
                    sentences.extend(self._drain_prose(flush_all=True))
                    self._buffer = rest
                    self._in_code_block = True
                    continue
                sentences.extend(self._drain_prose(flush_all=False))
                break

            fence_idx = self._buffer.find("```")
            if fence_idx == -1:
                keep = _longest_tag_prefix(self._buffer, "```")
                self._buffer = self._buffer[len(self._buffer) - keep :] if keep else ""
                break

            self._buffer = self._buffer[fence_idx + 3 :]
            self._in_code_block = False
            if not self._code_notice_emitted:
                sentences.append(_CODE_SPOKEN_NOTICE)
                self._code_notice_emitted = True

        return sentences

    def _drain_prose(self, flush_all: bool) -> list[str]:
        if not self._buffer:
            return []

        # Hold back trailing partial backticks so split "``" + "`" isn't emitted as prose
        holdback = ""
        if not flush_all:
            keep = _longest_tag_prefix(self._buffer, "```")
            if keep > 0:
                holdback = self._buffer[-keep:]
                self._buffer = self._buffer[:-keep]

        # Do not split URLs (http://... or https://...) mid-string on '.'
        if not flush_all and re.search(r"https?://\S+$", self._buffer):
            self._buffer += holdback
            return []

        parts = _SENTENCE_BOUNDARY.split(self._buffer)
        if len(parts) <= 1 and not flush_all:
            self._buffer += holdback
            return []

        emit_parts = parts if flush_all else parts[:-1]
        remainder = "" if flush_all else (parts[-1] or "")

        sentences: list[str] = []
        pending_short = ""
        for part in emit_parts:
            piece = (pending_short + " " + part).strip() if pending_short else part.strip()
            if not piece:
                continue
            if len(piece) >= self._min_length or flush_all:
                sentences.append(piece)
                pending_short = ""
            else:
                pending_short = piece

        if pending_short:
            if sentences:
                sentences[-1] = f"{sentences[-1]} {pending_short}"
            elif flush_all:
                sentences.append(pending_short)
            else:
                remainder = f"{pending_short} {remainder}" if remainder else pending_short

        self._buffer = (remainder + holdback) if (remainder or holdback) else ""
        return sentences

    def flush(self) -> str | None:
        """Flush and return any remaining buffered speech after the stream ends."""
        if self._in_code_block:
            self._in_code_block = False
            self._buffer = ""
            if not self._code_notice_emitted:
                self._code_notice_emitted = True
                return _CODE_SPOKEN_NOTICE
            return None

        sentences = self._drain_prose(flush_all=True)
        self._buffer = ""
        return " ".join(sentences).strip() or None

    def reset(self) -> None:
        """Clear the internal buffer and state."""
        self._buffer = ""
        self._in_code_block = False
        self._code_notice_emitted = False


def stream_sentences(token_generator):
    """Wrap a token stream and yield complete TTS-ready sentences."""
    streamer = SentenceStreamer()
    for token in token_generator:
        for sentence in streamer.feed(token):
            yield sentence
    final = streamer.flush()
    if final:
        yield final
