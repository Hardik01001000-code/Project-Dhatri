"""Minimal sentence boundary splitter for BrainThread -> SpeakThread pipelining."""

from __future__ import annotations

import re

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|(?<=\n)")


class SentenceStreamer:
    """Accumulates streamed text and splits into complete sentences."""

    def __init__(self, min_length: int = 12) -> None:
        self._buffer = ""
        self._min_length = min_length

    def feed(self, token: str) -> list[str]:
        if not token:
            return []
        self._buffer += token
        parts = _SENTENCE_BOUNDARY.split(self._buffer)
        if len(parts) <= 1:
            return []
        out = [p.strip() for p in parts[:-1] if p.strip()]
        self._buffer = parts[-1] or ""
        return out

    def flush(self) -> str | None:
        rem = self._buffer.strip()
        self._buffer = ""
        return rem or None

    def reset(self) -> None:
        self._buffer = ""


def stream_sentences(token_generator):
    streamer = SentenceStreamer()
    for token in token_generator:
        for sentence in streamer.feed(token):
            yield sentence
    final = streamer.flush()
    if final:
        yield final
